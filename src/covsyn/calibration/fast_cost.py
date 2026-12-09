"""A cost function that reduces inside the worker processes instead of the parent.

Why this exists
---------------
Batching the simulations into fewer pool tasks (SIMULATIONS_PER_TASK, finding E64) took one
objective evaluation from 0.1235 s to 0.0436 s on the benchmark vector, and the real run 6
search from 0.1284 s to 0.0663 s per evaluation. What is left is no longer task dispatch: it
is (a) shipping 300 whole simulation results -- contact matrices included -- back to the
parent, and (b) the parent then walking all of them single-threaded.

Every one of those parent-side passes is per case, so each worker can do its own share:

  * the Cheng 2020 six-bin contact and infection counts are COUNTS, so they add across cases
    and across tasks, and integer addition is exact in any order;
  * the energy-distance test matrix is one row per case;
  * measure_outcomes() needs a couple of dozen scalars per index case, after which the
    cross-case parts (a variance, two percentiles, some means) are cheap.

So the workers return counts, matrix rows and scalars, and no contact matrix ever crosses the
process boundary. The read-only demographic parameters are sent once per worker through the
pool initializer rather than once per task.

Bit-identity
------------
The binning is not reimplemented here: since E84 both this module and the parent-side
reference call cheng_recording.case_bins() one case at a time, in the same order, and
_case_matrix_row() calls the same convert_synthetic_data_to_test_matrix(). Only the aggregation
moved. Run
verify_fast_cost.py to check the total cost and every cost part against
firefly_optimizer.cost_function() on real parameter vectors; adopt this only if that reports
identical output.
"""
import copy
import time
import traceback

import numpy as np
import psutil

from covsyn.calibration import cheng_recording
from covsyn.calibration import firefly_optimizer as fo
from covsyn.calibration.cost_parts import LAST as LAST_COST_PARTS
from covsyn.model import scenario
from covsyn.model.contact_measures import (at_work_days_before_onset, contacts_per_day_at_work,
                                           contacts_per_day_before_onset, is_employed,
                                           largest_spreader_percentile, offspring_dispersion,
                                           one_day_counts, one_day_shape)
from covsyn.data_processing.rw_data_processing import convert_synthetic_data_to_test_matrix
from covsyn.runtime import profiling, timings

LAYERS = ['household', 'school', 'workplace', 'health_care', 'municipality']
MATRIX = {L: ('school_class_contacts_matrix' if L == 'school' else f'{L}_contacts_matrix')
          for L in LAYERS}
# The three groups the objective scores, in cheng_recording.GROUPS' order; the second element
# names the layers each is built from. 'Cheng others' is the sum of the other three layers.
CHENG_GROUPS = (('Household', ('Household',)),
                ('Health care', ('Health care',)),
                ('Cheng others', ('School', 'Workplace', 'Municipality')))

# B95: the reported energy term does not contribute to the total cost.
COST_INCLUDES_ENERGY = False


_WORKER_DEMOGRAPHIC_PARAMETERS = None
_WORKER_TAIWAN_MATRIX_COLUMNS = None
_WORKER_STAGE_TIMING = False
_WORKER_PROFILE = None
_WORKER_PROCESS = None
_WORKER_CHENG = None
_WORKER_SIMULATIONS = None
_WORKER_TAIWAN_MATRIX = None
_WORKER_ICU_INFECTIOUS = 'model'  # B101: the model setting every simulation of this worker uses
_WORKER_HOSPITAL_RULES = 'b103'  # B109: the hospital rules every simulation of this worker uses


def init_worker(demographic_parameters, taiwan_matrix_columns, stage_timing=False,
                profile_dir=None, cheng=None, simulations=None, taiwan_matrix=None,
                icu_infectious='model', hospital_rules='b103'):
    """Give each worker the read-only data once, instead of once per task.

    Task 5: stage_timing times run_covid's stages in every task of this worker; profile_dir,
    when given, makes the worker profile its tasks into profile_dir/worker_<pid>.prof.
    Task 6: cheng, the Cheng et al. (2020) contact counts, attack rates and bin weights, and
    simulations, S (default fo.SIMULATIONS_PER_EVALUATION), are what evaluate_candidate needs;
    taiwan_matrix, the energy test's Taiwan data, spares it reading the file for every candidate.
    B101: icu_infectious, the model setting of covsyn.model.scenario, reaches every simulation.
    B109: hospital_rules, covsyn.model.scenario's, extends every simulated vector.
    """
    global _WORKER_DEMOGRAPHIC_PARAMETERS, _WORKER_TAIWAN_MATRIX_COLUMNS, _WORKER_STAGE_TIMING
    global _WORKER_PROFILE, _WORKER_PROCESS, _WORKER_CHENG, _WORKER_SIMULATIONS
    global _WORKER_TAIWAN_MATRIX, _WORKER_ICU_INFECTIOUS, _WORKER_HOSPITAL_RULES
    _WORKER_DEMOGRAPHIC_PARAMETERS = demographic_parameters
    _WORKER_TAIWAN_MATRIX_COLUMNS = taiwan_matrix_columns
    _WORKER_STAGE_TIMING = stage_timing
    _WORKER_CHENG = cheng
    _WORKER_SIMULATIONS = simulations
    _WORKER_TAIWAN_MATRIX = taiwan_matrix
    _WORKER_ICU_INFECTIOUS = icu_infectious
    _WORKER_HOSPITAL_RULES = scenario.checked_hospital_rules(hospital_rules)
    _WORKER_PROCESS = psutil.Process()  # this worker, for its memory reads (Task 5)
    _WORKER_PROFILE = None if profile_dir is None else profiling.start_worker_profile(profile_dir)


class _OneCase:
    """The shape convert_synthetic_data_to_test_matrix() expects, holding a single case."""

    __slots__ = ('_value',)

    def __init__(self, demographic, course, contact):
        self._value = ([demographic], None, [course], [contact])

    def result(self):
        return self._value


def _case_matrix_row(demographic, course, contact, columns):
    """This case's row of the energy-distance test matrix, from the original converter.

    The error's text instead when the converter fails: the row only feeds the energy term,
    which is reported but not charged (B95), so the parent records energy as NaN, reporting the
    failure once per evaluation rather than once per case (code review round 3).
    """
    dummy = np.empty((1, columns))
    try:
        return convert_synthetic_data_to_test_matrix([_OneCase(demographic, course, contact)],
                                                    dummy, 1)[0]
    except Exception as error:
        return f'{type(error).__name__}: {error}'


def workplace_scalars(course, contact, social=None):
    """The workplace targets' per-case parts, mirroring measure_outcomes().

    B64: the targets are over employed index cases. B75: they count the days before onset the
    case was at work only, as Fu 2010's diaries of a day at work do.
    """
    return {'employed': is_employed(social),
            'per_day_workplace_at_work': contacts_per_day_at_work(course, contact),
            'workplace_days': at_work_days_before_onset(course, contact)}


def _index_case_scalars(course, contact, social=None):
    """Everything measure_outcomes() needs from one index case, as plain numbers.

    Each entry mirrors one block of firefly_optimizer.measure_outcomes(); the cross-case parts
    (the negative-binomial k, the community median and p90, the means and shares) stay in the
    parent because they are not per case.
    """
    out = {}
    offspring = 0.0
    for layer in LAYERS:
        effective = contact[f'{layer}_effective_contacts']
        effective = [] if effective is None else list(effective)
        offspring += float(np.nansum(np.asarray(effective, dtype=float))) if effective else 0.0
        out[f'candidate_{layer}'] = len(effective)
        out[f'effective_{layer}'] = sum(1 for x in effective if x == 1)
    out['offspring'] = offspring

    onset = course['incubation_period']
    for layer in LAYERS:
        # B55: ordinary contacts only, see contact_measures.contacts_per_day_before_onset.
        out[f'per_day_{layer}'] = contacts_per_day_before_onset(course, contact, layer)

    # B103: one function for both objectives, so they stay bit-identical.
    out['medical_early'], out['medical_late'], out['medical_total'] = fo.medical_timing_counts(
        course, contact)
    out['first_visit'] = (course.get('first_visit_after_onset')
                          if course.get('hospital_visits_on') else None)

    out['expected'] = contact.get('expected_outcomes')
    out['community'] = len(contact['municipality_effective_contacts'] or [])
    out['community_days'] = one_day_counts(course, contact, 'municipality')  # B63
    out.update(workplace_scalars(course, contact, social))
    out['incubation_period'] = float(onset) if onset is not None else np.nan
    out['pre_onset_window'] = float(course['pre_onset_window'])
    out['infectious_after_onset'] = float(course['latent_period'] + course['infectious_period']
                                          - course['incubation_period'])   # B80
    out['positive_test_date'] = float(course['positive_test_date'])
    out['infection_day'] = float(course['infection_day'])
    out['date_of_critically_ill'] = float(course['date_of_critically_ill'])
    out['date_of_death'] = float(course['date_of_death'])
    out['date_of_recovery'] = float(course['date_of_recovery'])
    return out


def run_batch(seeds, P, columns):
    """One pool task, profiled in profile mode; see _run_batch."""
    if _WORKER_PROFILE is None:
        return _run_batch(seeds, P, columns)
    _WORKER_PROFILE.enable()  # Task 5: the task only, not the wait for the next one
    try:
        return _run_batch(seeds, P, columns)
    finally:
        _WORKER_PROFILE.disable()


def _run_batch(seeds, P, columns):
    """One pool task: run several simulations and return only what the parent needs.

    Per simulation: the index case's scalars, and per CASE (in order) the Cheng bins and the
    test-matrix row. The parent concatenates these in task order, which reproduces the pooled
    order the original code built with np.append.

    The deepcopy guards against run_covid() mutating demographic_parameters, which is why
    _cost_function() deepcopied it for every evaluation and why each task then got its own
    unpickled copy. Measured in Task 6, run_covid changed none of it in 9,000 simulations,
    3,000 seeds each of runs 10, 18 and 19's best vectors, 18 of them with more than one case;
    test_task6_candidate keeps runs 10 and 19 checked. Sending it once through the pool
    initializer instead would make the worker's copy persist across tasks AND across
    evaluations, letting mutations accumulate;
    copying from the pristine global per task restores exactly the original semantics -- every
    task in every evaluation starts from the same untouched state -- while still shipping the
    0.21 MB object to each worker once rather than once per task.

    It is NOT what caused the first version of this module to differ from the parent-side code.
    That was a missing per-group term (the Health care bin weights, see _cost_function below);
    adding this deepcopy did not move the discrepancy by a single bit. Keep it anyway -- a
    mutation would spread through the worker -- but do not read it as the fix for that bug.
    """
    clock = timings.TaskClock(_WORKER_STAGE_TIMING, _WORKER_PROCESS)  # Task 5: returned beside the results
    return _simulate(seeds, P, columns, clock), clock.record()


def _simulate(seeds, P, columns, clock):
    """The simulations of _run_batch, timed on clock; see _run_batch for the deepcopy.

    One copy serves the call: a task of cost_function's, or, since Task 6, a candidate's S
    simulations. run_covid changed none of it in Task 6's measurement (see _run_batch), which
    test_task6_candidate keeps checked; a copy per simulation took 19% of a profile's time.
    """
    demographic_parameters = copy.deepcopy(_WORKER_DEMOGRAPHIC_PARAMETERS)
    # B109: the simulations see the extended vector; the penalty (_cost) reads the box's own.
    P = scenario.with_hospital_rules(P, _WORKER_HOSPITAL_RULES)
    out = []
    for seed in seeds:
        started = time.perf_counter_ns()
        (demographic_list, social_list, course_list, contact_list), profile = (
            cheng_recording.simulate(seed, P, demographic_parameters, stage_times=clock.stage_ns,
                                     icu_infectious=_WORKER_ICU_INFECTIOUS))
        simulated = time.perf_counter_ns()
        clock.run_covid_ns += simulated - started
        cases = []
        for j, (course, contact) in enumerate(zip(course_list, contact_list)):
            # E84: recorded as Cheng's investigation did; the index case with its arrival.
            cases.append((cheng_recording.case_bins(course, contact, profile if j == 0 else None),
                          _case_matrix_row(demographic_list[j], course, contact, columns),
                          not np.isnan(course['incubation_period'])))
        index = (_index_case_scalars(course_list[0], contact_list[0],
                                     social_list[0] if social_list else None)
                 if course_list and contact_list else None)
        out.append((index, cases))
        clock.reduction_ns += time.perf_counter_ns() - simulated
        clock.simulations += 1
    return out


def reduce_outcomes(scalars):
    """The cross-case half of measure_outcomes(), fed by _index_case_scalars().

    Every key of OUTCOME_TARGETS is always present (NaN when nothing supports it) so the
    progress CSV keeps a stable set of columns, exactly as measure_outcomes() does.
    """
    measured = {name: np.nan for name in fo.OUTCOME_TARGETS}
    if not scalars:
        return measured
    n = len(scalars)

    offspring = np.array([s['offspring'] for s in scalars], dtype=float)
    k = offspring_dispersion(offspring)  # B61, same estimator as measure_outcomes()
    if np.isfinite(k):
        measured['offspring_k'] = k
    measured['largest_spreader_percentile'] = largest_spreader_percentile(offspring)  # B92

    use_expected = all(s['expected'] is not None for s in scalars)
    for layer in LAYERS:
        measured[f'daily_{layer}'] = float(
            np.mean([s[f'per_day_{layer}'] for s in scalars]))
        if use_expected:
            # E95: mirrors firefly_optimizer.measure_outcomes, on the same grid values.
            candidate = 0
            effective = 0
            for s in scalars:
                candidate += (s['expected']['expected_contacts_municipality']
                              if layer == 'municipality' else s[f'candidate_{layer}'])
                effective += s['expected'][f'expected_infections_{layer}']
        else:
            candidate = sum(s[f'candidate_{layer}'] for s in scalars)
            effective = sum(s[f'effective_{layer}'] for s in scalars)
        if candidate:
            measured[f'sar_{layer}'] = effective / candidate
        key = f'infections_per_index_{layer}'
        if key in measured:
            measured[key] = effective / n

    medical_total = sum(s['medical_total'] for s in scalars)
    if medical_total:
        measured['medical_late_share'] = sum(s['medical_late'] for s in scalars) / medical_total
        measured['medical_early_share'] = sum(s['medical_early'] for s in scalars) / medical_total
    measured.update(fo.first_visit_measures([s.get('first_visit') for s in scalars]))
    # B76: as measure_outcomes, the layer's candidate count over the index cases.
    measured['health_care_contacts_per_index'] = sum(
        s['candidate_health_care'] for s in scalars) / n

    community = np.array([s['community'] for s in scalars], dtype=float)
    measured['community_zero_share'] = float(np.mean(community == 0))
    # E73: mirrors measure_outcomes -- the charged median over every index case, the tail
    # statistics over the non-zero ones.
    measured['community_median'] = float(np.median(community))
    nonzero = community[community > 0]
    if len(nonzero) > 20:
        median, p90 = float(np.median(nonzero)), float(np.percentile(nonzero, 90))
        measured['community_p90'] = p90
        if median > 0:
            measured['community_tail_ratio'] = p90 / median
    # B63: the one-day community shape against Fu 2010, as in measure_outcomes.
    measured['community_day_zero_share'], measured['community_day_p90'] = one_day_shape(
        [s['community_days'] for s in scalars])
    employed = [s for s in scalars if s['employed']]
    if employed:
        measured['daily_workplace_employed'] = float(np.nanmean(
            [s['per_day_workplace_at_work'] for s in employed]))
        measured['workplace_day_zero_share'], measured['workplace_day_p90'] = one_day_shape(
            [s['workplace_days'] for s in employed])

    incubation = np.array([s['incubation_period'] for s in scalars], dtype=float)
    symptomatic = ~np.isnan(incubation)
    measured['asymptomatic_share'] = float(np.mean(~symptomatic))
    if symptomatic.any():
        measured['incubation_mean'] = float(np.nanmean(incubation))

    pre_onset = np.array([s['pre_onset_window'] for s in scalars], dtype=float)
    if np.isfinite(pre_onset).any():
        measured['pre_onset_window_mean'] = float(np.nanmean(pre_onset))
        # E96: over symptomatic cases only, as in firefly_optimizer.measure_outcomes.
        measured['pre_onset_zero_share'] = float(np.mean(pre_onset[np.isfinite(pre_onset)] == 0))
    # B80: as measure_outcomes, symptomatic cases only.
    after_onset = np.array([s['infectious_after_onset'] for s in scalars], dtype=float)
    if np.isfinite(after_onset).any():
        measured['infectious_after_onset_median'] = float(np.nanmedian(after_onset))

    positive = np.array([s['positive_test_date'] for s in scalars], dtype=float)
    infection_day = np.array([s['infection_day'] for s in scalars], dtype=float)
    onset_to_confirmation = (positive - infection_day - incubation)[symptomatic]
    if np.isfinite(onset_to_confirmation).any():
        measured['onset_to_confirmation'] = float(np.nanmedian(onset_to_confirmation))

    critical = np.array([s['date_of_critically_ill'] for s in scalars], dtype=float)
    death = np.array([s['date_of_death'] for s in scalars], dtype=float)
    icu = ~np.isnan(critical)
    dead = ~np.isnan(death)
    if symptomatic.sum():
        measured['icu_share_of_symptom'] = float(icu.sum() / symptomatic.sum())
    if icu.sum():
        measured['death_share_of_icu'] = float(dead.sum() / icu.sum())
    measured['case_fatality'] = float(dead.mean())

    recovery = np.array([s['date_of_recovery'] for s in scalars], dtype=float)
    measured.update(fo.course_timing(recovery, positive, critical, infection_day, incubation,
                                     symptomatic))
    return measured


def cost_function(P, demographic_parameters, executor, Cheng_contact_array, Cheng_attack_rate,
                  norm_weights, seed_offset=0, simulations=None):
    """Same contract as firefly_optimizer.cost_function, including the 1e6 on failure (E31).

    seed_offset shifts the simulation seeds; 0, the default, is the objective the optimizer
    uses. revalidation.py scores candidates on other offsets (E87). simulations (Task 5) is S,
    by default fo.SIMULATIONS_PER_EVALUATION; only profile mode changes it.
    """
    timings.LAST.clear()  # Task 5: this evaluation's timings, for the optimiser's table
    try:
        return _cost_function(P, demographic_parameters, executor, Cheng_contact_array,
                              Cheng_attack_rate, norm_weights, seed_offset, simulations)
    except Exception:
        traceback.print_exc()
        print('fast_cost: simulation failed for this parameter vector, charging '
              f'{fo.FAILED_EVALUATION_COST:g}', flush=True)
        LAST_COST_PARTS.clear()
        LAST_COST_PARTS.update(_failed_parts())
        return fo.FAILED_EVALUATION_COST


def evaluate_candidate(P, seed_offset):
    """One pool task that scores one candidate on its S seeds from seed_offset (Task 6).

    The worker runs all S simulations, pools them and computes the cost exactly as
    cost_function does across its tasks, from the inputs init_worker gave it: S is the
    worker's simulations, by default fo.SIMULATIONS_PER_EVALUATION. A simulation that raises
    charges fo.FAILED_EVALUATION_COST with NaN parts, as cost_function does (E31).

    Returns:
        The cost, its parts (cost_parts.LAST's keys) and the task's timing fields for
        timings_evaluation.csv, its start and end and cost_reduction_s included; the parent
        adds its dispatch and wait.

    Raises:
        RuntimeError: The worker was not initialised with the objective's inputs.
    """
    if _WORKER_CHENG is None:
        raise RuntimeError('evaluate_candidate needs a worker initialised by init_worker '
                           'with cheng= (Task 6)')
    if _WORKER_PROFILE is None:
        return _evaluate_candidate(P, seed_offset)
    _WORKER_PROFILE.enable()  # Task 5: the task only, not the wait for the next one
    try:
        return _evaluate_candidate(P, seed_offset)
    finally:
        _WORKER_PROFILE.disable()


def _evaluate_candidate(P, seed_offset):
    """evaluate_candidate's work, profiled or not."""
    clock = timings.TaskClock(_WORKER_STAGE_TIMING, _WORKER_PROCESS)
    reduction_ns = 0
    try:
        cost, parts, _, reduction_ns = _simulate_and_score(P, seed_offset, clock)
    except Exception:
        traceback.print_exc()
        print('fast_cost: simulation failed for this parameter vector, charging '
              f'{fo.FAILED_EVALUATION_COST:g}', flush=True)
        cost, parts = fo.FAILED_EVALUATION_COST, _failed_parts()
    timing = timings.summarise_tasks([clock.record()])
    timing.update(start_unix_s=round(clock.start, 6), end_unix_s=round(time.time(), 6),
                  cost_reduction_s=timings.seconds(reduction_ns))
    return cost, parts, timing


def _simulate_and_score(P, seed_offset, clock):
    """The worker's S simulations from seed_offset, pooled and scored (Task 6).

    Returns:
        The cost, its parts, the pooled results (_pool's) and the reduction's nanoseconds.
    """
    case_limit = (fo.SIMULATIONS_PER_EVALUATION if _WORKER_SIMULATIONS is None
                  else _WORKER_SIMULATIONS)
    taiwan_data_matrix = (np.load('./variable/Taiwan_data_matrix.npy')
                          if _WORKER_TAIWAN_MATRIX is None else _WORKER_TAIWAN_MATRIX)
    seeds = list(range(seed_offset, seed_offset + case_limit))
    # The candidate's simulations share one copy of the vector, as each of cost_function's
    # tasks gets one by pickling, so the penalty reads the vector as given.
    results = _simulate(seeds, copy.deepcopy(P), _WORKER_TAIWAN_MATRIX_COLUMNS, clock)
    reducing = time.perf_counter_ns()
    pooled = _pool([results], case_limit)
    cost, parts = _cost(P, pooled, case_limit, taiwan_data_matrix, *_WORKER_CHENG)
    return cost, parts, pooled, time.perf_counter_ns() - reducing


def _failed_parts():
    """The cost parts of an evaluation whose simulation failed: all NaN (E31)."""
    return dict(cost_contact=np.nan, cost_attack_rate=np.nan, cost_energy=np.nan,
                cost_penalty=np.nan, cost_outcome=np.nan, cost_contact_household=np.nan,
                cost_contact_healthcare=np.nan, cost_contact_others=np.nan,
                **{f'measured_{k}': np.nan for k in fo.OUTCOME_TARGETS})


def _cost_function(P, demographic_parameters, executor, Cheng_contact_array, Cheng_attack_rate,
                   norm_weights, seed_offset=0, simulations=None):
    source_case_number = fo.SIMULATIONS_PER_EVALUATION if simulations is None else simulations
    repeat_number = 1
    case_limit = source_case_number * repeat_number
    taiwan_data_matrix = np.load('./variable/Taiwan_data_matrix.npy')
    columns = taiwan_data_matrix.shape[1]

    seeds = list(range(seed_offset, seed_offset + case_limit))
    P_copy = copy.deepcopy(P)
    batches = [seeds[i:i + fo.SIMULATIONS_PER_TASK]
               for i in range(0, len(seeds), fo.SIMULATIONS_PER_TASK)]
    dispatch_start = time.perf_counter_ns()
    futures = [executor.submit(run_batch, batch, P_copy, columns) for batch in batches]
    dispatch_ns = time.perf_counter_ns() - dispatch_start

    tasks = []
    wait_ns = 0

    def results_in_task_order():
        """Each task's results as it comes back, timing the wait for it."""
        nonlocal wait_ns
        for future in futures:
            waited = time.perf_counter_ns()
            results, task = future.result()
            wait_ns += time.perf_counter_ns() - waited
            tasks.append(task)
            yield results

    pooled = _pool(results_in_task_order(), case_limit)
    total_cost, parts = _cost(P, pooled, case_limit, taiwan_data_matrix, Cheng_contact_array,
                              Cheng_attack_rate, norm_weights)
    LAST_COST_PARTS.clear()
    LAST_COST_PARTS.update(parts)
    # Task 5: the cost reduction is the parent's time after dispatching that was not spent
    # waiting for a task: the pooling of the tasks' counts and rows, then the cost itself.
    timings.LAST.update(
        timings.summarise_tasks(tasks),
        dispatch_s=timings.seconds(dispatch_ns), wait_s=timings.seconds(wait_ns),
        cost_reduction_s=timings.seconds(
            time.perf_counter_ns() - dispatch_start - dispatch_ns - wait_ns))
    return total_cost


def _pool(task_results, case_limit):
    """Pool the per-case results of the tasks, in task order, as the original code did.

    Returns the index cases' scalars, the three groups' six-bin counts, the test-matrix rows
    and the number of symptomatic cases among the pooled ones.
    """
    index_scalars = []
    bins = np.zeros((len(CHENG_GROUPS), 2, 6))
    rows = []
    symptomatic_cases = 0
    for results in task_results:
        for index, cases in results:
            if index is not None:
                index_scalars.append(index)
            for case_bins, case_row, symptomatic in cases:
                # Only the first `case_limit` POOLED cases feed the Cheng fit and the test
                # matrix: the original truncated the concatenated lists at that length, so
                # cases beyond it were never counted. Stopping here keeps that exactly.
                if len(rows) >= case_limit:
                    continue
                bins += case_bins
                rows.append(case_row)
                symptomatic_cases += symptomatic
    return index_scalars, bins, rows, symptomatic_cases


def _cost(P, pooled, case_limit, taiwan_data_matrix, Cheng_contact_array, Cheng_attack_rate,
          norm_weights):
    """The total cost and its parts from the pooled results; the same in a worker (Task 6)."""
    index_scalars, bins, rows, symptomatic_cases = pooled
    columns = taiwan_data_matrix.shape[1]

    max_Cheng_contact = np.max(Cheng_contact_array)
    norm_Cheng_contact_array = Cheng_contact_array / max_Cheng_contact
    max_Cheng_attack_rate = np.max(Cheng_attack_rate)
    norm_Cheng_attack_rate = Cheng_attack_rate / max_Cheng_attack_rate

    contact_costs = []
    attack_rate_costs = []
    contact_scale = fo.cheng_contact_scale(symptomatic_cases)   # E86
    for i in range(len(CHENG_GROUPS)):
        contact_array = bins[i, 0].astype(float)
        infection_array = bins[i, 1].astype(float)
        norm_contact_array = contact_array / max_Cheng_contact
        attack_rate = np.divide(infection_array, contact_array,
                                out=np.zeros_like(infection_array), where=contact_array != 0)
        norm_attack_rate = attack_rate / max_Cheng_attack_rate
        norm_Cheng_data = norm_Cheng_contact_array[i]
        norm_Cheng_attack = norm_Cheng_attack_rate[i]
        # The Health care group weights its last two bins double. Missing this was the one
        # real defect the bit-identity check caught: it moved cost_contact_healthcare by 0.13
        # on every vector while leaving the other two groups exact, which is what pointed at a
        # per-group term rather than at the binning.
        if CHENG_GROUPS[i][0] == 'Health care':
            weights = np.array([1, 1, 1, 1, 2, 2])
            cost = np.sum(((norm_contact_array * contact_scale - norm_Cheng_data) * weights) ** 2)
        else:
            cost = np.sum((norm_contact_array * contact_scale - norm_Cheng_data) ** 2)
        attack_rate_cost = np.nansum(((norm_attack_rate - norm_Cheng_attack) * norm_weights[i]) ** 2)
        contact_costs.append(cost)
        attack_rate_costs.append(attack_rate_cost)

    def energy():
        failed = [row for row in rows[:case_limit] if isinstance(row, str)]
        if failed:
            raise ValueError(f'{len(failed)} cases had no test-matrix row; the first: '
                             f'{failed[0]}')
        synthetic_data_matrix = np.ones((case_limit, columns)) * np.nan
        for i, row in enumerate(rows[:case_limit]):
            synthetic_data_matrix[i] = row
        return fo.energy_statistic(taiwan_data_matrix, synthetic_data_matrix)  # B91

    energy_cost = fo.reported_energy(energy)  # B95

    # Since 2026-11-23 (user decision) the energy term is reported in cost_energy but not
    # charged: no parameter responds to it alone (probe_term_sensitivity, e737d4c). The total
    # skips it rather than weighting it by 0, so a NaN energy cannot reach the total.
    contact_cost = sum(contact_costs)
    attack_cost = fo.ATTACK_RATE_WEIGHT * sum(attack_rate_costs)
    penalty = fo.physiology_penalty(P)
    measured = reduce_outcomes(index_scalars)
    # The sampled share stays in the log next to the charged probability (E95, E96).
    measured['pre_onset_zero_share_sampled'] = measured['pre_onset_zero_share']
    measured['pre_onset_zero_share'] = fo.pre_onset_zero_probability(P)
    outcome = fo.outcome_penalty(measured)
    total_cost = contact_cost + attack_cost + penalty + outcome

    parts = dict(
        cost_contact=float(contact_cost), cost_attack_rate=float(attack_cost),
        cost_energy=float(energy_cost), cost_penalty=float(penalty),
        cost_outcome=float(outcome),
        cost_contact_household=float(contact_costs[0]),
        cost_contact_healthcare=float(contact_costs[1]),
        cost_contact_others=float(contact_costs[2]),
        **{f'measured_{k}': float(v) for k, v in measured.items()})
    return total_cost, parts
