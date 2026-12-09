import numpy as np
import random
from collections.abc import Sequence
from functools import lru_cache
from scipy import stats


LAYER_NAMES = ('household', 'school', 'workplace', 'health_care', 'municipality')
# B69: the layers whose group a case infected there shares with its infector.
SHARED_GROUP_LAYERS = ('household', 'school', 'workplace')

# ----------------------------------------------------------------------------------------
# Phase D constants (covsyn_decisions.md B17-B36). Everything here is either taken from a
# named source or recorded as an explicit assumption; none of it is optimized by firefly.
# ----------------------------------------------------------------------------------------

# B26: days between the infector being confirmed and the contact being isolated by the
# contact-tracing team. Taiwan CDC traced and quarantined named contacts within about a day
# of confirmation (PMC7605820); drawn as Poisson(1) so it varies between cases.
TRACING_DELAY_MEAN = 1.0

# B74: quarantine breach probability of a first-wave seed in home quarantine (professor,
# 2026-10-28; replaces the B68 household-only rule with its factor 0.21). A quarantined seed
# meets the same layers as one outside quarantine, health care excepted (B68), and every
# infection probability is multiplied by this value. It is calibrated so that the 122
# quarantined seeds of the 2020-04-12 scenario infect as many people as in the data:
# 'confirmed' 3 (household infections during quarantine, 209->246, 228->247, 195->386, checked
# against the Taiwan CDC press releases), 'with_unclear' 5 (also 277->269 and 122->307, whose
# infection may have been before or outside the quarantine). Calibration:
# scripts/calibrate_quarantine_breach.py with the run 19 selected vector (B75, B76; candidate
# 60), 1000 runs: with p = 1 a quarantined seed infects 0.392 people; p = 0.058 gives 3.03 and
# p = 0.097 gives 5.10 people (run 18: 0.057 and 0.095). Recalibrate when the vector changes.
# 2026-11-02, under B78 A2 (imported_delay), 400 runs: with p = 1 a quarantined seed infects
# 0.360 people; p = 0.061 gives 2.97 and p = 0.099 gives 4.92 people.
QUARANTINE_BREACH = {'confirmed': 0.061, 'with_unclear': 0.099}

# B31: the work group actually met inside an enterprise. Chen 2022 (BMJ Open 12:e055643)
# Table 5 reports the cases per workplace cluster rising only from 3 to 8 (median 4) while
# the median staff count of the enterprises runs from 16 to 650 -- a 40-fold change in the
# company against a 2.7-fold change in the circle that infects each other. That is a power
# law with exponent log(2.7)/log(40) = 0.27, which is what is used here instead of the
# earlier assumption that the circle is a company-independent log-normal: a five-person firm
# cannot contain a ten-person work group, and Taiwan's enterprises are small (half of them
# have fewer than five employees), so the flat version broke exactly where most cases are.
# The coefficient is set so that the median group matches the Taiwan tracing records of
# 2-2.5 coworker contacts per index case after the contact probability is applied.
WORK_GROUP_EXPONENT = 0.27
WORK_GROUP_COEFFICIENT = 3.0
# Spread around that mean, so two people in identical firms do not meet identical numbers.
WORK_GROUP_LOG_SIGMA = 0.6

# B23: health care contacts do not stop at isolation -- an isolated or hospitalised patient
# keeps meeting nurses and doctors, which is what Cheng 2020's "8+ days after onset" medical
# contact bin (256/697) is made of. The window is extended by at most this many days beyond
# isolation, and the attack rate on those days is multiplied by the protection factor
# because the staff are wearing PPE by then. Both are assumptions; no Taiwan source gives
# the in-hospital contact rate of a confirmed case.
# 14 days in the first Phase D run put 78.5% of medical contacts 8 or more days after onset
# against Cheng 2020's 37%; shortening it to 10 in the second run sent that share to 0.0%,
# because the optimizer simply moved the symptomatic contact peak from 9.1 to 1.2 days after
# onset and 92% of the medical contacts piled into the 0-3 day bin. The window was the wrong
# lever: it is back at 14, and the share of late medical contacts is now a measured target in
# the objective (medical_late_share), so the peak cannot be moved to avoid it.
HEALTH_CARE_POST_ISOLATION_DAYS = 14
HEALTH_CARE_POST_ISOLATION_PROTECTION = 0.25

# B20 / B33: age dependence of severity, relative to the 20-39 reference group, for the four
# age bands used everywhere else in CovSyn (0-19, 20-39, 40-59, 60+). Derived from Verity
# 2020 (Lancet Infect Dis 20:669) Table 1: the symptomatic-to-hospitalised proportions give
# the symptom->ICU gradient and IFR/hospitalisation gives the ICU->death gradient. The
# absolute level is not taken from Verity -- it stays with P[196] / P[197], which are
# calibrated to Taiwan's own cascade (B33) -- only the shape is.
SYMPTOM_TO_ICU_AGE_RR = np.array([0.05, 1.0, 2.8, 6.4])
ICU_TO_DEATH_AGE_RR = np.array([0.10, 1.0, 2.3, 12.8])
AGE_BAND_EDGES = (20, 40, 60)

# B54: municipality mass events, P[199]..P[203], appended after P[198] so every existing
# index keeps its meaning. The Gamma-Poisson count of B27 has an exponential tail
# (P(N >= 446) ~ 2e-16 at run 10), while 3 of the 38 first-wave tracing records with a
# known community count list 446, 822 and 850 contacts; those 7 records with >= 100 contacts
# hold 84% of all community contacts. An event therefore adds a heavy-tailed number of
# contacts, met once. P[203] scales their attack rate; it is locked at 1 for now, so the
# events change the contact-count distribution only.
COMMUNITY_EVENT_FIRST_INDEX = 199
COMMUNITY_EVENT_FIELDS = ('probability', 'exponent', 'min_size', 'max_size', 'risk_ratio')
EXPECTED_CONTACT_GRID = 2.0 ** 20   # resolution of the expected event contacts (B55)

# B62 (2026-10-16, the professor's instruction at the 2026-10-12 meeting): every case draws ONE
# community contact count from a single scale-free distribution, P(N = n) proportional to
# (n + s)^-alpha for n = 0..COMMUNITY_MAX_CONTACTS, instead of a Gamma-Poisson count plus a
# yes/no mass event (B27 + B54), whose two parts made the simulated CCDF show two groups of
# people that the Taiwan data do not. alpha = P[204], appended so every older vector keeps the
# B27 / B54 model; s = P[28], whose meaning changes from the mean count to the shift (the body
# of the distribution and its zero share). With P[204] present no mass event is drawn.
COMMUNITY_POWER_LAW_INDEX = 204
COMMUNITY_MAX_CONTACTS = 1000       # Taiwan's largest community record is 850 (B54)

# B64 (2026-10-24, the professor's instruction at the 2026-10-19 meeting): the work group no
# longer has a hard cap and no longer grows as a power of the company size. Every coworker of a
# small company is met (a two-person company always meets the other person), and the share met
# falls as the company grows, so the MEAN group is (n - 1) a / (a + n - 1) for a company of n
# people: about n - 1 when n is much smaller than a, and about a in a large company. The group
# is drawn around that mean with negative-binomial variance (Gamma shape k), so a large company
# can still put many people in one room now and then; it never exceeds the n - 1 coworkers.
# a = P[205], k = P[206], appended so older vectors keep B31's group. They are calibrated to
# Fu 2010's coworker contacts of employed people, weighted to the 2010 population, on a day at
# work (B75, replacing B70's average day now that work_calendar gives the model days off: mean
# 4.96, zero share 27.4%, p90 13; covid19-research scripts/summarize_taiwan_contact_data.py
# at_work()).
WORK_GROUP_SATURATION_INDEX = 205
WORK_GROUP_DISPERSION_INDEX = 206
# B65 (2026-10-24, professor 2026-10-12): the delay between an infector's confirmation and the
# isolation of the contact is a parameter, P[207], instead of the constant TRACING_DELAY_MEAN.
# Older vectors keep the constant.
TRACING_DELAY_INDEX = 207


def work_group_parameters(P: Sequence[float]) -> tuple[float, float] | None:
    """Read the work group saturation a = P[205] and Gamma shape k = P[206] (B64).

    Args:
        P: The full parameter vector.

    Returns:
        (a, k), or None for a vector that ends before P[206] (run 17 and earlier).

    Raises:
        ValueError: a or k is not finite and positive.
    """
    if len(P) <= WORK_GROUP_DISPERSION_INDEX:
        return None
    a = float(P[WORK_GROUP_SATURATION_INDEX])
    k = float(P[WORK_GROUP_DISPERSION_INDEX])
    if not (np.isfinite(a) and a > 0.0 and np.isfinite(k) and k > 0.0):
        raise ValueError(f'work group parameters a={a}, k={k} must be finite and positive')
    return a, k


def tracing_delay_mean(P: Sequence[float]) -> float:
    """Mean of the Poisson contact-tracing delay: P[207] when present, else TRACING_DELAY_MEAN (B65)."""
    if len(P) <= TRACING_DELAY_INDEX:
        return TRACING_DELAY_MEAN
    delay = float(P[TRACING_DELAY_INDEX])
    if not np.isfinite(delay) or delay < 0.0:
        raise ValueError(f'tracing delay mean {delay} must be finite and non-negative')
    return delay


# B103 (2026-12-07, professor): "a probability for detection during hospital visit for other
# reasons". A case may visit a health care facility on any day -- before onset for other
# reasons (v_o = P[208]), after onset because it is ill (v_s = P[209]) -- and a visit while the
# case is detectable (from the end of the latent period) finds the infection with probability
# q_o = P[210] before onset or when asymptomatic, q_s = P[211] after onset. The case's own
# confirmation (Gamma P[43..45]), tracing and intensive care stay; isolation is the earliest.
# The health care contacts before isolation are met on the visit days, so Cheng et al.
# (2020)'s early contacts (visits around onset) and late ones (repeated visits before a late
# confirmation) can both appear; one contact curve could not give both (test of 2026-12-07).
# Appended so that every older vector keeps the model it was calibrated with.
HOSPITAL_VISIT_FIRST_INDEX = 208
HOSPITAL_VISIT_COUNT = 4


def hospital_visit_parameters(P: Sequence[float]) -> tuple[float, float, float, float] | None:
    """Read (v_o, v_s, q_o, q_s) = P[208..211] (B103), or None for an older, shorter vector.

    Raises:
        ValueError: A value is not a probability in [0, 1].
    """
    if len(P) < HOSPITAL_VISIT_FIRST_INDEX + HOSPITAL_VISIT_COUNT:
        return None
    values = tuple(float(v) for v in
                   P[HOSPITAL_VISIT_FIRST_INDEX:HOSPITAL_VISIT_FIRST_INDEX + HOSPITAL_VISIT_COUNT])
    for v in values:
        if not (np.isfinite(v) and 0.0 <= v <= 1.0):
            raise ValueError(f'hospital visit probabilities {values} must lie in [0, 1]')
    return values


# B104 (2026-12-08): the weight of a visit day, and of the isolation day, relative to a hospital
# day after isolation when a health care contact's day is drawn. B103's equal weights put most
# contacts on the ~15 hospital days, past the infectious period, and almost halved the contacts
# met while infectious and before isolation (3,000 index cases, B103 r1: 0.55 -> 0.31 per case).
# Fixed, not calibrated (OpenAI review of 2026-12-08); appended so the B103 vectors keep their
# equal weights.
HOSPITAL_VISIT_WEIGHT_INDEX = 212


def hospital_visit_day_weight(P: Sequence[float]) -> float | None:
    """Read the visit-day weight P[212] (B104), or None for a vector that ends before it.

    Raises:
        ValueError: The weight is not finite and positive.
    """
    if len(P) <= HOSPITAL_VISIT_WEIGHT_INDEX:
        return None
    weight = float(P[HOSPITAL_VISIT_WEIGHT_INDEX])
    if not np.isfinite(weight) or weight <= 0.0:
        raise ValueError(f'hospital visit day weight {weight} must be finite and positive')
    return weight


# B105 (2026-12-08): the health care contacts first met in hospital (from the isolation day) are
# met again on each following day with P[22] until the first day without contact, as the
# original curve did for every health care contact (Task 10 r1: 5.55 days per contact). B103
# met each contact on one day, cutting the exposure while infectious and before isolation by
# about 70% (0.94 -> 0.29 contact-days per index case); the setting check of 2026-12-08 found
# it. Outpatient visits keep one-day contacts (a clinic's staff and patients are not met again
# the next day); a stay in hospital before confirmation is not modelled (OpenAI review of
# 2026-12-08). P[213] = 1 turns it on, fixed; shorter vectors keep B104.
HOSPITAL_WARD_REPEAT_INDEX = 213


# B109 (2026-12-10): B103's one-day contacts cut the unprotected exposure before isolation by
# 82-98% against the original repeating contacts (paired attribution, 3,000 index cases per
# B103 fit, 2026-12-09); B104 and B105 did not restore it. P[213] = 2 (revisit): a contact first
# met at a visit before isolation is met again, with P[22] each time, at every later visit
# before isolation and on the isolation day, as at a return to the same facility (the model has
# no facility identity, so this is an assumption). P[213] = 3 (daily): every contact recurs on
# each following day with P[22] until the first day without contact, the original curve's rule
# on B103's first days; a diagnostic control, since outpatient contacts are not met daily
# (OpenAI review of 2026-12-10).
HOSPITAL_REPEAT_MODES = {1.0: 'ward', 2.0: 'revisit', 3.0: 'daily'}


def hospital_repeat_mode(P: Sequence[float]) -> str | None:
    """Read the repeat rule P[213]: None, 'ward' (B105), 'revisit' or 'daily' (B109).

    None for 0 or a vector that ends before P[213].

    Raises:
        ValueError: P[213] is not 0, 1, 2 or 3.
    """
    if len(P) <= HOSPITAL_WARD_REPEAT_INDEX:
        return None
    value = float(P[HOSPITAL_WARD_REPEAT_INDEX])
    if value == 0.0:
        return None
    if value not in HOSPITAL_REPEAT_MODES:
        raise ValueError(f'hospital contact repeat switch {value} must be 0, 1, 2 or 3')
    return HOSPITAL_REPEAT_MODES[value]


# B108 (2026-12-09, professor): "test adding people that are non-symptomatic and that only get
# caught when they visit the hospital for some other reason". B18 found every infection; P[214]
# switches to undetected asymptomatic infections: 1 keeps tracing and visits as routes, 2 finds an
# asymptomatic case only at a visit. An undetected case keeps its isolation day at the end of its
# infectious period (so it spreads as before), is not confirmed, and is not a tracing source.
UNDETECTED_ASYMPTOMATIC_INDEX = 214
UNDETECTED_ASYMPTOMATIC_MODES = {1.0: 'traced', 2.0: 'visit_only'}


def undetected_asymptomatic_mode(P: Sequence[float]) -> str | None:
    """Read the B108 switch P[214]: None (off, or a shorter vector), 'traced' or 'visit_only'.

    Raises:
        ValueError: P[214] is not 0, 1 or 2.
    """
    if len(P) <= UNDETECTED_ASYMPTOMATIC_INDEX:
        return None
    value = float(P[UNDETECTED_ASYMPTOMATIC_INDEX])
    if value == 0.0:
        return None
    if value not in UNDETECTED_ASYMPTOMATIC_MODES:
        raise ValueError(f'undetected asymptomatic switch {value} must be 0, 1 or 2')
    return UNDETECTED_ASYMPTOMATIC_MODES[value]


def tracing_source_day(source_course: dict) -> float:
    """The confirmation day its contacts are traced from; NaN for an undetected case (B108)."""
    if source_course.get('detected', True) is False:
        return np.nan
    return source_course['positive_test_date']


def observed_runs(runs: list) -> list:
    """The runs whose index case was confirmed (B108); older output is returned as it is.

    Under the B108 switch an asymptomatic infection no route finds is never confirmed, so it
    is not a case in Taiwan's or Cheng et al. (2020)'s data: the index-case checks keep only
    the runs whose index case was found. A record without 'detected' predates the switch.
    """
    if not any('detected' in r['course'][0] for r in runs):
        return runs
    return [r for r in runs if r['course'][0].get('detected', True)]


def assign_health_care_days(contacts: int, visit_days: Sequence[int], isolation: int,
                            window_end: int, rng: np.random.Generator,
                            visit_weight: float | None = None, repeat_p: float | None = None,
                            repeat_rng: np.random.Generator | None = None,
                            repeat_mode: str = 'ward') -> np.ndarray:
    """Meet each health care contact on one health care day (B103).

    The health care days are the visits before isolation, the isolation day (the case is
    confirmed or admitted) and the days in hospital after it up to window_end. Each contact is
    met once, on a day drawn with equal weight; the total number of contacts is drawn by the
    caller as before (P[21]), so the visits move the contacts in time without adding to them.
    With repeat_p, contacts are met again by repeat_mode: 'ward' (B105) from the isolation day
    on consecutive days; 'revisit' (B109) at later visits before isolation and on the isolation
    day; 'daily' (B109) every contact on consecutive days. The first days stay as without.

    Returns:
        Boolean matrix (contacts x window_end + 1); no rows when there is no contact or no day.
    """
    width = int(window_end) + 1
    days = sorted({int(d) for d in visit_days if 0 <= d < isolation}
                  | set(range(int(isolation), int(window_end) + 1)))
    days = [d for d in days if d < width]
    if contacts <= 0 or not days:
        return np.zeros((0, width), dtype=bool)
    matrix = np.zeros((int(contacts), width), dtype=bool)
    if visit_weight is None:  # B103
        chosen = rng.choice(days, size=int(contacts))
    else:  # B104: visits before isolation and the isolation day weigh visit_weight
        weights = np.array([visit_weight if d <= isolation else 1.0 for d in days])
        chosen = rng.choice(days, size=int(contacts), p=weights / weights.sum())
    matrix[np.arange(int(contacts)), chosen] = True
    if repeat_p is not None:
        if repeat_mode not in HOSPITAL_REPEAT_MODES.values():
            raise ValueError(f'unknown hospital contact repeat mode {repeat_mode!r}')
        if repeat_rng is None:
            raise ValueError('hospital contact repeats need their own repeat_rng')
        if repeat_mode == 'revisit':  # B109: later visits and the isolation day, each with P[22]
            returns = [d for d in days if d <= isolation]
            for row, first in enumerate(chosen):
                if first >= isolation:
                    continue
                for day in returns:
                    if day > first and repeat_rng.random() < repeat_p:
                        matrix[row, day] = True
        else:  # B105 ward contacts, or B109 daily for every contact
            for row, first in enumerate(chosen):
                if repeat_mode == 'ward' and first < isolation:
                    continue
                day = int(first) + 1
                while day < width and repeat_rng.random() < repeat_p:
                    matrix[row, day] = True
                    day += 1
    return matrix


def draw_work_group(coworkers: int, saturation: float, shape: float) -> int:
    """Draw the work group met inside a company with this many coworkers (B64).

    Args:
        coworkers: Other people in the company, n - 1.
        saturation: a, the mean group of a large company.
        shape: Gamma shape k of the negative-binomial spread.

    Returns:
        The group size, in [0, coworkers].
    """
    if coworkers <= 0:
        return 0
    mean = coworkers * saturation / (saturation + coworkers)
    group = np.random.poisson(np.random.gamma(shape, mean / shape))
    return int(min(group, coworkers))


def community_power_law_exponent(P: Sequence[float]) -> float | None:
    """Read the community count exponent P[204] (B62).

    Args:
        P: The full parameter vector.

    Returns:
        The exponent, or None for a vector that ends before P[204] (run 16 and earlier).

    Raises:
        ValueError: The exponent is not finite and positive.
    """
    if len(P) <= COMMUNITY_POWER_LAW_INDEX:
        return None
    exponent = float(P[COMMUNITY_POWER_LAW_INDEX])
    if not np.isfinite(exponent) or exponent <= 0.0:
        raise ValueError(f'community power-law exponent {exponent} must be finite and positive')
    return exponent


@lru_cache(maxsize=256)
def _community_count_cdf(exponent: float, shift: float, max_count: int) -> np.ndarray:
    counts = np.arange(0, max_count + 1, dtype=float)
    weights = (counts + shift) ** -exponent
    cdf = np.cumsum(weights) / np.sum(weights)
    cdf.setflags(write=False)
    return cdf


def expected_community_contact_count(exponent: float, shift: float,
                                     max_count: int = COMMUNITY_MAX_CONTACTS) -> float:
    """Mean of P(N = n) proportional to (n + shift)^-exponent on 0..max_count (B62).

    Under B62 P[28] is the shift, not the mean, so a figure that shows the model's mean count
    must compute it here (code review 2026-11-09, F3). It reads the draw's own CDF, so the
    two cannot drift apart.

    Args:
        exponent: Tail exponent alpha, positive.
        shift: Shift s of the distribution, positive.
        max_count: Largest count.

    Returns:
        The expected community contact count.
    """
    cdf = _community_count_cdf(float(exponent), max(float(shift), 1e-6), int(max_count))
    pmf = np.diff(cdf, prepend=0.0)
    return float(np.dot(np.arange(len(pmf), dtype=float), pmf))


def draw_community_contact_count(exponent: float, shift: float,
                                 max_count: int = COMMUNITY_MAX_CONTACTS) -> int:
    """Draw one community contact count from P(N = n) proportional to (n + shift)^-exponent (B62).

    Inverse-CDF sampling with a single uniform from the global numpy stream, like every other
    draw in this module. The shift is kept away from 0 so that n = 0 has a finite weight.

    Args:
        exponent: Tail exponent alpha, positive.
        shift: Shift s of the distribution, positive; it sets the body and the zero share.
        max_count: Largest count.

    Returns:
        The count, in [0, max_count].
    """
    cdf = _community_count_cdf(float(exponent), max(float(shift), 1e-6), int(max_count))
    index = int(np.searchsorted(cdf, np.random.random(), side='right'))
    return min(index, int(max_count))


def community_event_parameters(P: Sequence[float]) -> dict[str, float | int] | None:
    """Read the mass-event parameters P[199..203] (B54).

    Args:
        P: The full parameter vector.

    Returns:
        A dict keyed by COMMUNITY_EVENT_FIELDS, with integer min_size and max_size, or None
        for a vector that ends before P[199] (run 10 and earlier).

    Raises:
        ValueError: The block is partial, not finite, or out of range, so a malformed
            vector cannot silently run the pre-B54 model.
    """
    extra = len(P) - COMMUNITY_EVENT_FIRST_INDEX
    if extra <= 0:
        return None
    if extra < len(COMMUNITY_EVENT_FIELDS):
        raise ValueError(f'parameter vector has {len(P)} entries: the community event block '
                         f'P[199..203] needs all {len(COMMUNITY_EVENT_FIELDS)}')
    values = [float(P[COMMUNITY_EVENT_FIRST_INDEX + i])
              for i in range(len(COMMUNITY_EVENT_FIELDS))]
    if not np.all(np.isfinite(values)):
        raise ValueError(f'community event parameters must be finite: {values}')
    event = dict(zip(COMMUNITY_EVENT_FIELDS, values, strict=True))
    event['min_size'] = int(round(event['min_size']))
    event['max_size'] = int(round(event['max_size']))
    if not 0.0 <= event['probability'] <= 1.0:
        raise ValueError(f"event probability {event['probability']} is outside [0, 1]")
    if event['exponent'] <= 0.0:
        raise ValueError(f"event size exponent {event['exponent']} must be positive")
    if not 1 <= event['min_size'] <= event['max_size']:
        raise ValueError(f"event sizes need 1 <= min_size <= max_size, got "
                         f"{event['min_size']} and {event['max_size']}")
    if event['risk_ratio'] < 0.0:
        raise ValueError(f"event risk ratio {event['risk_ratio']} must not be negative")
    return event


@lru_cache(maxsize=64)
def _event_size_cdf(exponent: float, min_size: int, max_size: int) -> np.ndarray:
    sizes = np.arange(min_size, max_size + 1)
    weights = sizes.astype(float) ** -exponent
    cdf = np.cumsum(weights) / np.sum(weights)
    # Cached and shared by every later draw, so it must not be modifiable in place.
    cdf.setflags(write=False)
    return cdf


def draw_event_size(exponent: float, min_size: int, max_size: int) -> int:
    """Draw one event size from P(S = s) proportional to s^-exponent (B54).

    Inverse-CDF sampling with a single uniform from the global numpy stream, like every
    other draw in this module.

    Args:
        exponent: Power-law exponent gamma, positive.
        min_size: Smallest event size, at least 1.
        max_size: Largest event size, at least min_size.

    Returns:
        The event size, in [min_size, max_size].
    """
    cdf = _event_size_cdf(float(exponent), int(min_size), int(max_size))
    index = int(np.searchsorted(cdf, np.random.random(), side='right'))
    return int(min_size) + min(index, len(cdf) - 1)


def expected_event_size(exponent: float, min_size: int, max_size: int, room: float) -> float:
    """E[min(S, room)] for the event size S of draw_event_size() (B55).

    Args:
        exponent: Power-law exponent gamma, positive.
        min_size: Smallest event size, at least 1.
        max_size: Largest event size, at least min_size.
        room: People of the municipality left after the ordinary contacts; caps each event.

    Returns:
        The expected number of event contacts given that an event happens.
    """
    if room <= 0:
        return 0.0
    # room is almost always above max_size, so the cap, not room, is the cache key.
    return _expected_capped_event_size(float(exponent), int(min_size), int(max_size),
                                       float(min(room, max_size)))


def model_community_mean(P: Sequence[float], room: float) -> tuple[float, str]:
    """The model's mean community contacts per case, and a label naming what it is made of.

    Under B62 the scale-free count's own mean; before it, B27's lambda = P[28] plus B54's
    expected event contacts, named in the label only when an event can happen (code review
    2026-11-09).

    Args:
        P: The full parameter vector.
        room: People of the smallest municipality, which caps each event (B54).

    Returns:
        The mean and its label, such as 'lambda 3.10 + mass events'.
    """
    exponent = community_power_law_exponent(P)
    if exponent is not None:
        return (expected_community_contact_count(exponent, P[28]),
                f'shift {P[28]:.2f}, alpha {exponent:.2f}')
    event = community_event_parameters(P)
    if event is None or event['probability'] == 0:
        return float(P[28]), f'lambda {P[28]:.2f}'
    return (P[28] + event['probability'] * expected_event_size(
        event['exponent'], int(event['min_size']), int(event['max_size']), room),
        f'lambda {P[28]:.2f} + mass events')


@lru_cache(maxsize=256)
def _expected_capped_event_size(exponent, min_size, max_size, cap):
    cdf = _event_size_cdf(exponent, min_size, max_size)
    pmf = np.diff(np.concatenate([[0.0], cdf]))
    sizes = np.arange(min_size, max_size + 1)
    return float(np.sum(np.minimum(sizes, cap) * pmf))


@lru_cache(maxsize=None)
def _capped_gamma_mean(shape, cap):
    """E[min(X, cap)] for X ~ Gamma(shape, 1/shape), which has mean 1 before capping.

    Used to rescale the capped case-level multiplier back to mean 1 so that capping does
    not quietly lower every layer's average attack rate (B17)."""
    scale = 1.0 / shape
    below = stats.gamma.cdf(cap, a=shape + 1, scale=scale)
    above = stats.gamma.sf(cap, a=shape, scale=scale)
    mean = below + cap * above
    return mean if mean > 1e-6 else 1.0


def age_band(age):
    """Index of CovSyn's four age bands (0-19, 20-39, 40-59, 60+) for a single age."""
    if age < AGE_BAND_EDGES[0]:
        return 0
    if age < AGE_BAND_EDGES[1]:
        return 1
    if age < AGE_BAND_EDGES[2]:
        return 2
    return 3


def size_weighted_pmf(pmf, first_size=1):
    """Re-weight a distribution over group sizes so that a randomly chosen PERSON, not a
    randomly chosen group, is sampled (decisions B29 household, B30 school, B31 workplace).

    pmf[i] is the probability of a group whose size is i + first_size. A person is
    first_size + i times more likely to sit in such a group, so the person-weighted
    probability is proportional to (i + first_size) * pmf[i]. Household sizes are stored as
    "number of other members", hence first_size = 1; school and workplace store the size
    itself, hence first_size = 0.
    """
    pmf = np.asarray(pmf, dtype=float)
    sizes = np.arange(len(pmf), dtype=float) + first_size
    weighted = pmf * sizes
    total = weighted.sum()
    return pmf if total <= 0 else weighted / total


_PERSON_WEIGHT_CACHE = {}


def apply_person_weighting(family_size_dict, school_p, workplace_p):
    """Person-weight every social-context size distribution (B29, B30, B31).

    Called once per simulation but the input is the same object for every simulation of an
    evaluation, so the result is cached against the identity of the inputs (which are also
    kept alive by the cache, so the identities cannot be reused by another object)."""
    key = (id(family_size_dict), id(school_p), id(workplace_p))
    cached = _PERSON_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached[1]

    # School is NOT re-weighted here. school_p is a histogram over SCHOOLS, and a school
    # holds several classes, so the weight a random student deserves is pupils = class size x
    # number of classes, not class size alone. Weighting by class size closed only two thirds
    # of the gap (18.2 -> 22.6 against the 25.7 a Taiwanese first-grader actually experiences)
    # because large schools have both bigger classes and more of them (r = 0.64), finding
    # E39. The weighting is now done at source in get_school_data(), where the number of
    # classes is still available, so doing it again here would double-count it.
    weighted = ({city: size_weighted_pmf(p, first_size=1) for city, p in family_size_dict.items()},
                school_p,
                {job: size_weighted_pmf(p, first_size=0) for job, p in workplace_p.items()})
    _PERSON_WEIGHT_CACHE.clear()
    _PERSON_WEIGHT_CACHE[key] = ((family_size_dict, school_p, workplace_p), weighted)
    return weighted


def build_layer_age_distributions(age_p, gender_p, student_p, employment_p):
    """Age distribution of the contacts met in each social layer.

    Every layer used to draw the contact age from the population distribution, so school
    contacts were not school-aged and workplace contacts were not of working age. School and
    workplace are re-weighted by the probability of being a student / being employed at that
    age; household, health care and municipality keep the population distribution because the
    input data carries no age structure for them (the household data gives sizes only).
    """
    age_p = np.asarray(age_p, dtype=float)
    age_p = age_p / np.sum(age_p)
    gender = np.asarray(gender_p, dtype=float)
    gender = gender / np.clip(gender.sum(axis=1, keepdims=True), 1e-12, None)
    student = (gender[:, 0] * np.asarray(student_p[0], dtype=float)
               + gender[:, 1] * np.asarray(student_p[1], dtype=float))
    employed = (gender[:, 0] * np.asarray(employment_p[0], dtype=float)
                + gender[:, 1] * np.asarray(employment_p[1], dtype=float))

    def reweight(w):
        w = age_p * np.asarray(w, dtype=float)
        total = np.sum(w)
        return age_p if total <= 0 else w / total

    return {'household': age_p,
            'school': reweight(student),
            'workplace': reweight(employed),
            'health_care': age_p,
            'municipality': age_p}


class Draw_demographic_data:
    def __init__(self, age_p, gender_p, student_p, employment_p, job_p, age, gender=None):
        """gender: 'Male' or 'Female' to fix it, as for a seed case taken from the Taiwan
        case data (B66); None draws it from the population, as before."""
        self.fixed_gender = gender
        self.age_p = age_p
        self.gender_p = gender_p
        self.male_student_p = student_p[0]
        self.female_student_p = student_p[1]
        self.male_employment_p = employment_p[0]
        self.female_employment_p = employment_p[1]
        self.job_list = job_p['job_list']
        self.male_part_time_job_p = job_p['part_time_job_p'][0]
        self.female_part_time_job_p = job_p['part_time_job_p'][1]
        self.male_full_time_job_p = job_p['full_time_job_p'][0]
        self.female_full_time_job_p = job_p['full_time_job_p'][1]
        self.age = age

    def draw_age(self):
        if np.isnan(self.age):
            self.age = random.choices(
                np.arange(100+1), weights=self.age_p)[0]

        return (self.age)

    def draw_gender(self):
        if self.fixed_gender is not None:
            self.gender = self.fixed_gender
            return (self.gender)
        self.gender = random.choices(
            ['Male', 'Female'], weights=self.gender_p[self.age])[0]

        return (self.gender)

    def draw_occupation(self):
        # Decide student or not
        if self.gender == 'Male':
            student_state = random.choices(
                ['Student', 'Not student'], weights=[self.male_student_p[self.age], 1-self.male_student_p[self.age]])[0]
        elif self.gender == 'Female':
            student_state = random.choices(
                ['Student', 'Not student'], weights=[self.female_student_p[self.age], 1-self.female_student_p[self.age]])[0]
        else:
            print('Student state error')

        # Decide employment or not
        if self.gender == 'Male':
            employment_state = random.choices(['Employment', 'Unemployment'], weights=[
                self.male_employment_p[self.age], 1-self.male_employment_p[self.age]])[0]
        elif self.gender == 'Female':
            employment_state = random.choices(['Employment', 'Unemployment'], weights=[
                self.female_employment_p[self.age], 1-self.female_employment_p[self.age]])[0]
        else:
            print('Employment state error')

        # Decide occupation
        self.job = []
        if (student_state == 'Student') & (employment_state == 'Employment') & (self.gender == 'Male'):
            self.job = random.choices(
                self.job_list, weights=self.male_part_time_job_p)[0]
        elif (student_state == 'Student') & (employment_state == 'Employment') & (self.gender == 'Female'):
            self.job = random.choices(
                self.job_list, weights=self.female_part_time_job_p)[0]
        elif (student_state == 'Not student') & (employment_state == 'Employment') & (self.gender == 'Male'):
            self.job = random.choices(
                self.job_list, weights=self.male_full_time_job_p)[0]
        elif (student_state == 'Not student') & (employment_state == 'Employment') & (self.gender == 'Female'):
            self.job = random.choices(
                self.job_list, weights=self.female_full_time_job_p)[0]

        return (self.job)

    def draw_demographic_data(self):
        self.draw_age()
        self.draw_gender()
        self.draw_occupation()


class Draw_social_data:
    def __init__(self, municipality_data, family_size_dict, school_p, workplace_p, demographic_data_object, hospital_p, hospital_size_p, hospital_sizes,
                 work_group=None):
        """work_group: (a, k) from work_group_parameters() for the B64 work group, or None
        for B31's."""
        self.work_group = work_group
        self.municipality_dict = municipality_data
        self.municipality_list = list(municipality_data.keys())
        self.municipality_p = np.fromiter(
            municipality_data.values(), dtype=int)/sum(municipality_data.values())
        self.family_size_dict = family_size_dict
        self.school_p = school_p
        self.workplace_p = workplace_p
        self.demographic_data_object = demographic_data_object
        self.hospital_p = hospital_p
        self.hospital_size_p = hospital_size_p
        self.hospital_sizes = hospital_sizes

    def draw_municipality_size(self):
        self.municipality = random.choices(
            self.municipality_list, weights=self.municipality_p)[0]
        self.municipality_size = self.municipality_dict[self.municipality]

        return (self.municipality_size)

    def draw_household_size(self):
        p = self.family_size_dict[self.municipality]
        self.household_size = random.choices(
            np.arange(len(p)), weights=p)[0]

        return (self.household_size)

    def draw_school_class_size(self):
        try:
            self.school_class_size = random.choices(np.arange(len(self.school_p[self.demographic_data_object.age])),
                                                    weights=self.school_p[self.demographic_data_object.age])[0]
        except:
            self.school_class_size = 0

        return (self.school_class_size)

    def draw_work_group_size(self):
        """Two-stage workplace context (B31): the employee-weighted census gives the size of
        the ENTERPRISE the case works for, and the work group actually met is that size
        capped by a log-normal group size that does not grow with the company (Chen 2022)."""
        try:
            self.enterprise_size = random.choices(np.arange(len(self.workplace_p[self.demographic_data_object.job])),
                                                  weights=self.workplace_p[self.demographic_data_object.job])[0]
        except:
            self.enterprise_size = 0

        if self.work_group is not None:
            # B64: no cap; the share of coworkers met falls with the company size.
            self.work_group_size = draw_work_group(self.enterprise_size - 1, *self.work_group)
        elif self.enterprise_size > 0:
            typical = WORK_GROUP_COEFFICIENT * self.enterprise_size ** WORK_GROUP_EXPONENT
            group = int(round(np.random.lognormal(
                mean=np.log(max(typical, 1e-6)) - WORK_GROUP_LOG_SIGMA ** 2 / 2,
                sigma=WORK_GROUP_LOG_SIGMA)))
            self.work_group_size = int(min(self.enterprise_size, max(group, 1)))
        else:
            self.work_group_size = 0

        return (self.work_group_size)

    def draw_clinic_size(self):
        hospital = random.choices(
            self.hospital_p[0], weights=self.hospital_p[1].astype(float))[0]
        hospital_size_index = random.choices(np.arange(
            len(self.hospital_size_p[hospital])), weights=self.hospital_size_p[hospital])[0]
        self.clinic_size = int(np.ceil(
            self.hospital_sizes[hospital][hospital_size_index]))

        return (self.clinic_size)

    def draw_social_data(self):
        self.draw_municipality_size()
        self.draw_household_size()
        self.draw_school_class_size()
        self.draw_work_group_size()
        self.draw_clinic_size()


# B98: when the contacts of a seed with a recorded course drop. 'icu' isolates it at ICU
# admission when that precedes confirmation (as B52 does for every case); 'confirmed' at
# confirmation, the day protection is known to have started.
OBSERVED_ISOLATION_RULES = ('icu', 'confirmed')
OBSERVED_EVENTS = ('onset', 'confirmed', 'icu', 'death', 'recovery')
# B100: infectious days after onset of a recorded seed that went to ICU, Gamma(shape, scale)
# fitted to van Kampen et al. 2021 (Nat Commun 12:267, https://doi.org/10.1038/s41467-020-20568-4):
# hospitalised patients shed infectious virus a median 8 days after onset, IQR 5-11; the fit
# gives a median 7.75 and quartiles 5.2 and 11.1.
SEVERE_POST_ONSET_GAMMA = (3.40, 2.52)


def _checked_observed_course(observed):
    """Return observed after checking it (B98), or None.

    Raises:
        ValueError: An unknown isolation rule, no confirmation day, or a recorded onset after
            confirmation.
    """
    if observed is None:
        return None
    if observed.get('isolation') not in OBSERVED_ISOLATION_RULES:
        raise ValueError(f"isolation must be one of {OBSERVED_ISOLATION_RULES}, got "
                         f"{observed.get('isolation')!r}")
    if observed.get('confirmed') is None:
        raise ValueError('an observed course needs its confirmation day')
    if observed.get('onset') is not None and observed['onset'] > observed['confirmed']:
        raise ValueError(f"onset day {observed['onset']} is after confirmation day "
                         f"{observed['confirmed']}")
    out = {key: observed.get(key) for key in (*OBSERVED_EVENTS, 'isolation')}
    out['severe'] = bool(observed.get('severe', False))
    return out


class Draw_course_of_disease_data:
    # Set by draw_course_of_disease(); declared here so apply_icu_isolation() is typed.
    monitor_isolation_period: int
    positive_test_date: float
    negative_test_date: np.ndarray

    def __init__(self, infection_day, latent_period_gamma, infectious_period_gamma, incubation_period_gamma, symptom_to_isolation_gamma,
                 asymptomatic_to_recovered_gamma, symptomatic_to_critically_ill_gamma, symptomatic_to_recovered_gamma,
                 critically_ill_to_recovered_gamma, infection_to_death_gamma, negative_to_confirmed_gamma,
                 natural_immunity_rate, transition_p, age=np.nan, source_confirmed_day=np.nan, age_p=None,
                 tracing_delay=TRACING_DELAY_MEAN,
                 onset_to_isolation_sample=None, observed_course=None,
                 icu_infectious='model', severe_rng=None, hospital_visits=None, visit_rng=None,
                 ward_rng=None, undetected_asymptomatic=None):
        self.infection_day = infection_day
        # B108: None (B18, every infection found), 'traced' or 'visit_only'.
        if undetected_asymptomatic not in (None, 'traced', 'visit_only'):
            raise ValueError(f'undetected_asymptomatic {undetected_asymptomatic!r} is unknown')
        self.undetected_asymptomatic = undetected_asymptomatic
        self.detected = True
        # B103: (v_o, v_s, q_o, q_s) of hospital_visit_parameters, or None for the model before
        # B103. The visits use their own stream (visit_rng) so the case's other draws are the
        # same with and without them.
        if hospital_visits is not None and visit_rng is None:
            raise ValueError('hospital_visits needs its own visit_rng')
        self.hospital_visits = hospital_visits
        self.visit_rng = visit_rng
        self.ward_rng = ward_rng  # B105: the repeats of the hospital contacts
        self.visit_days = []
        self.first_visit_after_onset = np.nan
        # B101: 'shedding' replaces the post-onset infectious days of an ICU case, drawn from
        # severe_rng (its own stream, so the case's other draws stay as under 'model').
        from covsyn.model.scenario import checked_icu_infectious
        self.icu_infectious = checked_icu_infectious(icu_infectious)
        if self.icu_infectious == 'shedding' and severe_rng is None:
            raise ValueError("icu_infectious='shedding' needs its own severe_rng")
        self.severe_rng = severe_rng
        # B98: a first-wave seed whose course is recorded in the data (onset, confirmation,
        # ICU, death, closure, in days from infection, and the 'isolation' rule); None draws
        # the course as for any other case.
        self.observed_course = _checked_observed_course(observed_course)
        # B103: a recorded seed keeps its recorded visits, confirmation and isolation (the
        # conditions of the reconstruction), so no visit is drawn for it.
        if self.observed_course is not None:
            self.hospital_visits = None
        # B20 / B26: the age of the case (severity depends on it) and the day its infector
        # was confirmed (contact tracing isolates this case shortly afterwards).
        self.age = age
        self.source_confirmed_day = source_confirmed_day
        # B78 option A2: an imported first-wave seed whose onset-to-isolation delay is drawn
        # from the imported cases of the data ('imported_delay'). None: the model's own delay.
        self.onset_to_isolation_sample = onset_to_isolation_sample
        self.age_p = age_p
        # B65: mean of the Poisson delay from the infector's confirmation to isolation.
        self.tracing_delay = tracing_delay
        self.latent_period_shape = latent_period_gamma['latent_period_shape']
        self.latent_period_scale = latent_period_gamma['latent_period_scale']
        self.infectious_period_shape = infectious_period_gamma['infectious_period_shape']
        self.infectious_period_scale = infectious_period_gamma['infectious_period_scale']
        self.incubation_period_shape = incubation_period_gamma['incubation_period_shape']
        self.incubation_period_scale = incubation_period_gamma['incubation_period_scale']
        self.symptom_to_isolation_shape = symptom_to_isolation_gamma['symptom_to_confirmed_shape']
        self.symptom_to_isolation_scale = symptom_to_isolation_gamma['symptom_to_confirmed_scale']
        self.symptom_to_isolation_loc = symptom_to_isolation_gamma['symptom_to_confirmed_loc']
        self.asymptomatic_to_recovered_shape = asymptomatic_to_recovered_gamma[
            'asymptomatic_to_recovered_shape']
        self.asymptomatic_to_recovered_scale = asymptomatic_to_recovered_gamma[
            'asymptomatic_to_recovered_scale']
        self.asymptomatic_to_recovered_loc = asymptomatic_to_recovered_gamma[
            'asymptomatic_to_recovered_loc']
        self.symptomatic_to_critically_ill_shape = symptomatic_to_critically_ill_gamma[
            'symptomatic_to_critically_ill_shape']
        self.symptomatic_to_critically_ill_scale = symptomatic_to_critically_ill_gamma[
            'symptomatic_to_critically_ill_scale']
        self.symptomatic_to_critically_ill_loc = symptomatic_to_critically_ill_gamma[
            'symptomatic_to_critically_ill_loc']
        self.symptomatic_to_recovered_shape = symptomatic_to_recovered_gamma[
            'symptomatic_to_recovered_shape']
        self.symptomatic_to_recovered_scale = symptomatic_to_recovered_gamma[
            'symptomatic_to_recovered_scale']
        self.symptomatic_to_recovered_loc = symptomatic_to_recovered_gamma[
            'symptomatic_to_recovered_loc']
        self.critically_ill_to_recovered_shape = critically_ill_to_recovered_gamma[
            'critically_ill_to_recovered_shape']
        self.critically_ill_to_recovered_scale = critically_ill_to_recovered_gamma[
            'critically_ill_to_recovered_scale']
        self.critically_ill_to_recovered_loc = critically_ill_to_recovered_gamma[
            'critically_ill_to_recovered_loc']
        self.infection_to_death_shape = infection_to_death_gamma['infection_to_death_shape']
        self.infection_to_death_scale = infection_to_death_gamma['infection_to_death_scale']
        self.negative_to_confirmed_shape = negative_to_confirmed_gamma[
            'negative_to_confirmed_shape']
        self.negative_to_confirmed_scale = negative_to_confirmed_gamma[
            'negative_to_confirmed_scale']
        self.negative_to_confirmed_loc = negative_to_confirmed_gamma[
            'negative_to_confirmed_loc']
        self.natural_immunity_rate = natural_immunity_rate
        self.infection_to_recovered_transition_p = transition_p[0]
        self.symptom_to_recovered_transition_p = transition_p[1]
        self.critically_ill_to_recovered_transition_p = transition_p[2]
        # B20: the two severity probabilities are population averages, so the age risk
        # ratios are divided by their population-weighted mean. That keeps P[196] / P[197]
        # interpretable as "the share of all cases" while giving the age gradient.
        self.symptom_to_icu_norm = self._age_rr_norm(SYMPTOM_TO_ICU_AGE_RR)
        # The second stage is conditional on already being in the ICU, and ICU cases are far
        # older than the population, so normalising the death ratios by the POPULATION age
        # distribution would leave the average death-given-ICU well above P[197] (a Simpson
        # effect). The weights used here are therefore the age distribution of ICU cases,
        # which the model itself implies: w_a * rr_icu_a.
        self.icu_to_death_norm = self._age_rr_norm(ICU_TO_DEATH_AGE_RR,
                                                   conditional_on=SYMPTOM_TO_ICU_AGE_RR)

    def _age_rr_norm(self, risk_ratios, conditional_on=None):
        if self.age_p is None:
            return 1.0
        p = np.asarray(self.age_p, dtype=float)
        p = p / np.sum(p)
        bands = np.array([age_band(a) for a in range(len(p))])
        weights = np.array([p[bands == b].sum() for b in range(4)])
        if conditional_on is not None:
            weights = weights * np.asarray(conditional_on, dtype=float)
            weights = weights / np.sum(weights)
        norm = float(np.sum(weights * np.asarray(risk_ratios, dtype=float)))
        return norm if np.isfinite(norm) and norm > 0 else 1.0

    def age_adjusted_probability(self, base_probability, risk_ratios, norm):
        """Scale a population-average transition probability by the case's age band."""
        if np.isnan(self.age):
            return float(np.clip(base_probability, 0.0, 1.0))
        ratio = float(risk_ratios[age_band(int(self.age))]) / norm
        return float(np.clip(base_probability * ratio, 0.0, 1.0))

    @staticmethod
    def truncated_gamma_sample(shape, scale, loc=0, lower_bound=None, upper_bound=None, size=1):
        # Calculate the CDFs at the bounds
        lower_cdf = stats.gamma.cdf(
            lower_bound - loc, a=shape, scale=scale) if lower_bound is not None else 0
        upper_cdf = stats.gamma.cdf(
            upper_bound - loc, a=shape, scale=scale) if upper_bound is not None else 1

        # Generate uniform random numbers between lower_cdf and upper_cdf
        u = np.random.uniform(lower_cdf, upper_cdf, size=size)

        # Use the percent point function (inverse of CDF) to get the truncated samples
        samples = stats.gamma.ppf(u, a=shape, scale=scale) + loc

        # The truncation point can sit beyond everything this Gamma can numerically produce
        # (cdf(lower_bound) rounds to 1), and ppf(1) is +inf. It happens while the optimizer
        # explores short recovery times against a long infectious period, and it used to
        # abort the whole run with an OverflowError. The draw then collapses onto the bound
        # that caused it, which is the closest value the distribution can still represent.
        if not np.all(np.isfinite(samples)):
            fallback = lower_bound if lower_bound is not None else upper_bound
            fallback = loc if fallback is None else fallback
            samples = np.where(np.isfinite(samples), samples, fallback)

        return samples

    def draw_latent_period(self):
        latent_period = round(np.random.gamma(
            shape=self.latent_period_shape, scale=self.latent_period_scale))

        return (latent_period)

    def draw_infectious_period(self):
        # Input:
        # infectious_period_scale = np.random.uniform(
        #     self.infectious_period_scale_lower_bound, self.infectious_period_scale_higher_bound)
        infectious_period = round(np.random.gamma(
            shape=self.infectious_period_shape, scale=self.infectious_period_scale))

        return (infectious_period)

    def draw_incubation_period(self, lower_bound=None, upper_bound=None):
        incubation_period = round(self.truncated_gamma_sample(
            shape=self.incubation_period_shape, scale=self.incubation_period_scale,
            loc=0, lower_bound=lower_bound, upper_bound=upper_bound)[0])
        # incubation_period = round(np.random.gamma(
        #     shape=self.incubation_period_shape, scale=self.incubation_period_scale))

        return (incubation_period)

    def draw_pre_onset_window(self):
        """Days between becoming infectious and developing symptoms (B22 (3)).

        The incubation period used to be drawn independently and then truncated at the
        latent period, which forced a fifth of the cases to have a zero-day pre-symptomatic
        infectious window. It is now built as incubation = latent + this window, so the
        window is a quantity of its own and P[41] / P[42] describe it instead of the whole
        incubation period."""
        window = round(np.random.gamma(shape=self.incubation_period_shape,
                                       scale=self.incubation_period_scale))
        return max(int(window), 0)

    def draw_symptom_to_isolation(self):
        """Symptom onset to confirmation/isolation of a case that presents by itself."""
        return max(0, round(np.random.gamma(
            shape=self.symptom_to_isolation_shape, scale=self.symptom_to_isolation_scale)
            + self.symptom_to_isolation_loc))

    def draw_time_from_infection_to_monitored_isolation(self):
        """Kept for backward compatibility with scripts that call it directly; the course of
        disease itself no longer uses it (isolation is now decided in draw_course_of_disease
        by whichever comes first, the case's own symptoms or contact tracing, B26)."""
        return self.draw_latent_period() + self.draw_pre_onset_window() + self.draw_symptom_to_isolation()

    def draw_date_of_positive_test(self):
        positive_test_date = self.infection_day + self.monitor_isolation_period + \
            np.round(np.random.normal(loc=0, scale=0.3))

        return (positive_test_date)

    def draw_date_of_negative_test(self):
        confirmed_to_negative_test = -round(np.random.gamma(
            shape=self.negative_to_confirmed_shape, scale=self.negative_to_confirmed_scale)
            + self.negative_to_confirmed_loc)

        return (confirmed_to_negative_test)

    def draw_time_from_asymptomatic_to_recovered(self, lower_bound=None):
        asymptomatic_to_recovered_time = round(self.truncated_gamma_sample(
            shape=self.asymptomatic_to_recovered_shape, scale=self.asymptomatic_to_recovered_scale,
            loc=self.asymptomatic_to_recovered_loc,
            lower_bound=lower_bound)[0])

        return (asymptomatic_to_recovered_time)

    def draw_time_from_symptomatic_to_critically_ill(self):
        symptomatic_to_critically_ill_time = round(np.random.gamma(
            shape=self.symptomatic_to_critically_ill_shape, scale=self.symptomatic_to_critically_ill_scale)
            + self.symptomatic_to_critically_ill_loc)
        # print(
        #     f'symptomatic_to_critically_ill_time: {symptomatic_to_critically_ill_time}')
        return (symptomatic_to_critically_ill_time)

    def draw_time_from_symptomatic_to_critically_ill_new(self, lower_bound=None, upper_bound=None):
        if upper_bound is not None and lower_bound > upper_bound:
            print('here')
            print(lower_bound, upper_bound)
            raise ValueError('lower_bound must be smaller than upper_bound')
        symptomatic_to_critically_ill_time = round(self.truncated_gamma_sample(
            shape=self.symptomatic_to_critically_ill_shape, scale=self.symptomatic_to_critically_ill_scale,
            loc=self.symptomatic_to_critically_ill_loc,
            lower_bound=lower_bound, upper_bound=upper_bound)[0])    # def draw_time_from_symptomatic_to_critically_ill(self):
    #     symptomatic_to_critically_ill_time = round(np.random.gamma(
    #         shape=self.symptomatic_to_critically_ill_shape, scale=self.symptomatic_to_critically_ill_scale)
    #         + self.symptomatic_to_critically_ill_loc)
        # print(
        #     f'symptomatic_to_critically_ill_time: {symptomatic_to_critically_ill_time}')
        return (symptomatic_to_critically_ill_time)

    def draw_time_from_symptomatic_to_recovered(self, lower_bound=None):
        symptomatic_to_recovered_time = round(self.truncated_gamma_sample(
            shape=self.symptomatic_to_recovered_shape, scale=self.symptomatic_to_recovered_scale,
            loc=self.symptomatic_to_recovered_loc, lower_bound=lower_bound)[0])

        return (symptomatic_to_recovered_time)

    def draw_time_from_critically_ill_to_recovered(self, lower_bound=None):
        """Days from ICU admission to closure, truncated below at lower_bound (E94)."""
        critically_ill_to_recovered_time = round(self.truncated_gamma_sample(
            shape=self.critically_ill_to_recovered_shape,
            scale=self.critically_ill_to_recovered_scale,
            loc=self.critically_ill_to_recovered_loc, lower_bound=lower_bound)[0])

        return (critically_ill_to_recovered_time)

    def draw_time_from_infection_to_death(self, lower_bound=None):
        """Days from infection to death, truncated below at lower_bound (E94)."""
        infection_to_death_time = round(self.truncated_gamma_sample(
            shape=self.infection_to_death_shape, scale=self.infection_to_death_scale,
            lower_bound=lower_bound)[0])

        return (infection_to_death_time)

    def draw_natural_immunity_status(self):
        natural_immunity_status = random.choices(
            [True, False], weights=[self.natural_immunity_rate, 1-self.natural_immunity_rate])[0]

        return (natural_immunity_status)

    def draw_hospital_visits(self, horizon: int) -> int | None:
        """Draw the health care visits on days 0..horizon and the day a visit finds the case (B103).

        Before onset (or for an asymptomatic case) a visit happens with probability v_o and
        finds the case with q_o; from onset on, v_s and q_s. A visit finds the case only from
        the end of the latent period, when the test can be positive. The visits are kept in
        visit_days; the drawing stops at the first detection.

        Returns:
            The day of the detecting visit, or None.
        """
        v_o, v_s, q_o, q_s = self.hospital_visits
        onset = self.incubation_period
        ill = np.isfinite(onset)
        self.visit_days = []
        for day in range(0, int(horizon) + 1):
            after_onset = ill and day >= onset
            if self.visit_rng.random() >= (v_s if after_onset else v_o):
                continue
            self.visit_days.append(day)
            if day >= self.latent_period and self.visit_rng.random() < (q_s if after_onset else q_o):
                return day
        return None

    def record_visits(self) -> None:
        """Keep the visits up to isolation and the first one on or after onset (B103).

        The case's own confirmation is a visit too, so a case confirmed by its symptoms has
        seen a doctor on its isolation day at the latest. first_visit_after_onset is counted
        from onset; NaN for an asymptomatic case or one isolated without a visit after onset.
        """
        iso = self.monitor_isolation_period
        self.visit_days = [d for d in self.visit_days if d <= iso]
        onset = self.incubation_period
        if not np.isfinite(onset):
            self.first_visit_after_onset = np.nan
            return
        seen = [d for d in self.visit_days if d >= onset]
        if self.isolation_route in ('symptom', 'visit') and iso >= onset:
            seen.append(iso)
        self.first_visit_after_onset = float(min(seen) - onset) if seen else np.nan

    def apply_icu_isolation(self) -> None:
        """Isolate a case on the day it is admitted to intensive care (B52, finding E81).

        Isolation is decided before the ICU day is drawn, so 74.5% of run 10's ICU cases
        entered the ICU while still meeting household, school and work contacts (C14). A
        patient in intensive care is hospitalised, so isolation moves back to the admission
        day, and the positive and negative test dates move with it to keep the confirming
        test at isolation (C07). Applied after the outcome is drawn and without drawing a
        random number, so the course-of-disease random stream is the same as before B52.
        """
        if not np.isfinite(self.date_of_critically_ill):
            return
        icu_day = int(np.floor(self.date_of_critically_ill - self.infection_day))
        shift = self.monitor_isolation_period - icu_day
        if shift <= 0:
            return
        self.monitor_isolation_period = icu_day
        self.positive_test_date = self.positive_test_date - shift
        self.negative_test_date = self.negative_test_date - shift
        self.isolation_route = 'critical'

    def draw_observed_course(self):
        """The course of a seed recorded in the data, with the model filling the gaps (B98).

        The recorded onset fixes the incubation period; the latent period is that onset minus
        a drawn pre-onset window, so the infectiousness profile and the onset share one time
        axis. A missing onset is drawn as for any case, no later than confirmation. Isolation
        is the confirmation day, or ICU admission when earlier under the 'icu' rule; the
        positive test is the confirmation. A recorded ICU, death or closure is kept; a missing
        closure is drawn after ICU, confirmation and the end of infectiousness.

        Returns:
            The same tuple as draw_course_of_disease().
        """
        obs = self.observed_course
        if obs['severe']:  # B100: the infectious period follows from the post-onset days
            self.infectious_period = np.inf
        else:
            self.infectious_period = max(1, self.draw_infectious_period())
        window = self.draw_pre_onset_window()
        if obs['onset'] is not None:
            self.incubation_period = int(obs['onset'])
            self.pre_onset_window = min(window, self.infectious_period, self.incubation_period)
            self.latent_period = self.incubation_period - self.pre_onset_window
        else:
            self.latent_period = max(0, self.draw_latent_period())
            self.pre_onset_window = min(window, self.infectious_period)
            self.incubation_period = min(int(self.latent_period + self.pre_onset_window),
                                         int(obs['confirmed']))
            self.latent_period = min(self.latent_period, self.incubation_period)
            self.pre_onset_window = self.incubation_period - self.latent_period
        if obs['severe']:
            shape, scale = SEVERE_POST_ONSET_GAMMA
            post_onset = max(1, int(round(np.random.gamma(shape, scale))))
            self.infectious_period = int(self.pre_onset_window + post_onset)
        infectious_end = self.latent_period + self.infectious_period

        isolation = obs['confirmed']
        if obs['isolation'] == 'icu' and obs['icu'] is not None:
            isolation = min(isolation, obs['icu'])
        self.monitor_isolation_period = int(max(0, isolation))
        self.isolation_route = 'observed'

        self.positive_test_date = self.infection_day + obs['confirmed']
        self.negative_test_date = np.array(
            [self.draw_date_of_negative_test() + self.positive_test_date])
        self.negative_test_status = np.array([True])

        def day(key):
            return np.nan if obs[key] is None else self.infection_day + obs[key]

        self.date_of_critically_ill = day('icu')
        self.date_of_death = day('death')
        self.date_of_recovery = day('recovery')
        if np.isnan(self.date_of_death) and np.isnan(self.date_of_recovery):
            earliest = max(self.infection_day + infectious_end, self.positive_test_date)
            if np.isfinite(self.date_of_critically_ill):
                start = self.date_of_critically_ill
                self.date_of_recovery = start + self.draw_time_from_critically_ill_to_recovered(
                    lower_bound=max(0, earliest - start))
            else:
                start = self.infection_day + self.incubation_period
                self.date_of_recovery = start + self.draw_time_from_symptomatic_to_recovered(
                    lower_bound=max(0, earliest - start))
        self.natural_immunity_status = self.draw_natural_immunity_status()
        return (self.monitor_isolation_period, self.latent_period, self.incubation_period,
                self.infectious_period, self.date_of_critically_ill, self.date_of_recovery,
                self.date_of_death, self.positive_test_date)

    def replace_icu_post_onset_days(self) -> None:
        """Replace an ICU case's infectious days after onset (B101).

        The days after onset are drawn from SEVERE_POST_ONSET_GAMMA on the case's own stream,
        so they may be shorter or longer than the model's; the infectious period ends no later
        than the case's death or closure. The onset, isolation and outcome stay as drawn.
        """
        shape, scale = SEVERE_POST_ONSET_GAMMA
        post_onset = max(1, int(round(self.severe_rng.gamma(shape, scale))))
        end = self.incubation_period + post_onset
        outcome = self.date_of_death if np.isfinite(self.date_of_death) else self.date_of_recovery
        if np.isfinite(outcome):
            end = min(end, outcome - self.infection_day)
        self.infectious_period = max(1, int(np.floor(end - self.latent_period)))

    def draw_course_of_disease(self):
        """Draw the whole course of disease for one case.

        Rewritten in Phase D (decisions B20, B22, B26, B33). Two structural changes:

        * Isolation is no longer a hypothetical onset drawn for everybody. It is now the
          earlier of (i) the case's own symptom onset plus the onset-to-confirmation delay
          and (ii) the day the contact-tracing team reaches it, which is the infector's
          confirmation date plus a short tracing delay. An asymptomatic case with no
          confirmed infector is therefore never isolated in time to cut its contacts short,
          which is the realistic behaviour; before, asymptomatic cases were isolated on a
          symptom date they never had.
        * Severity depends on age: the symptom->ICU and ICU->death probabilities are the
          calibrated population averages multiplied by the age risk ratio of the case.
        """
        if self.observed_course is not None:
            return self.draw_observed_course()
        self.latent_period = max(0, self.draw_latent_period())
        self.infectious_period = max(1, self.draw_infectious_period())
        infectious_end = self.latent_period + self.infectious_period

        # --- symptomatic or not -------------------------------------------------------
        asymptomatic = random.choices(
            [True, False],
            weights=[self.infection_to_recovered_transition_p,
                     1 - self.infection_to_recovered_transition_p])[0]
        if asymptomatic:
            self.incubation_period = np.nan
            self.pre_onset_window = np.nan
            own_isolation = np.inf
        else:
            # The window is capped at the infectious period so that symptoms still appear
            # while the case is shedding; the daily attack-rate profile is defined between
            # onset and the end of the infectious period and has no meaning otherwise. With
            # a window of about 2 days against an infectious period of 5-12 the cap binds
            # rarely, but it must be applied before the incubation period is formed.
            self.pre_onset_window = min(self.draw_pre_onset_window(), self.infectious_period)
            self.incubation_period = int(self.latent_period + self.pre_onset_window)
            if self.onset_to_isolation_sample is not None:   # B78 option A, 'imported_delay'
                delay = float(np.random.choice(self.onset_to_isolation_sample))
            else:
                delay = self.draw_symptom_to_isolation()
            own_isolation = self.incubation_period + delay

        # --- isolation: own symptoms or contact tracing, whichever comes first (B26) ---
        # B108 'visit_only': tracing does not find an asymptomatic case.
        # The delay is drawn either way, so the case's later draws stay paired with mode 1.
        traceable = not (asymptomatic and self.undetected_asymptomatic == 'visit_only')
        if np.isfinite(self.source_confirmed_day):
            traced_isolation = max(0, self.source_confirmed_day
                                   + np.random.poisson(self.tracing_delay)
                                   - self.infection_day)
            if not traceable:
                traced_isolation = np.inf
        else:
            traced_isolation = np.inf

        if np.isfinite(own_isolation) or np.isfinite(traced_isolation):
            isolation = min(own_isolation, traced_isolation)
            self.isolation_route = 'traced' if traced_isolation <= own_isolation else 'symptom'
        else:
            # Asymptomatic index case that nobody traces: it is found only once its own
            # infectious period is over. Reporting is still complete (decision B18).
            isolation = infectious_end
            self.isolation_route = 'untraced'
        isolation = int(max(0, round(isolation)))
        # B103: a visit before that day may find the case first.
        if self.hospital_visits is not None:
            detected = self.draw_hospital_visits(isolation)
            if detected is not None and detected < isolation:
                isolation, self.isolation_route = detected, 'visit'
        self.monitor_isolation_period = isolation
        # B108: an asymptomatic case that no route found is never confirmed.
        if self.undetected_asymptomatic is not None and asymptomatic:
            self.detected = self.isolation_route != 'untraced'

        # --- testing ------------------------------------------------------------------
        self.positive_test_date = self.draw_date_of_positive_test()
        self.negative_test_date = np.array(
            [self.draw_date_of_negative_test() + self.positive_test_date])
        false_negative_p = np.random.uniform(0.01, 0.3)  # Mourad2022_Discrete
        self.negative_test_status = np.array([random.choices(
            [True, False], weights=[1 - false_negative_p, false_negative_p])[0]])

        while (self.negative_test_date[-1] >= 0) & (self.negative_test_status[-1] == False):
            self.negative_test_date = np.append(self.negative_test_date, np.array(
                [self.draw_date_of_negative_test() + self.positive_test_date]))
            self.negative_test_status = np.append(self.negative_test_status, np.array([random.choices(
                [True, False], weights=[1 - false_negative_p, false_negative_p])]))

        # --- outcome ------------------------------------------------------------------
        self.date_of_critically_ill = np.nan
        self.date_of_death = np.nan
        self.date_of_recovery = np.nan

        # date_of_recovery is the day the case is closed (B28): it cannot fall before the end
        # of the infectious period, nor before the case is confirmed (E94: without the second
        # bound a symptomatic case could be released before its own positive test).
        confirmed = self.positive_test_date - self.infection_day
        if asymptomatic:
            self.date_of_recovery = self.infection_day + \
                self.draw_time_from_asymptomatic_to_recovered(
                    lower_bound=max(infectious_end, confirmed))
        else:
            onset_day = self.infection_day + self.incubation_period
            icu_probability = self.age_adjusted_probability(
                1 - self.symptom_to_recovered_transition_p, SYMPTOM_TO_ICU_AGE_RR,
                self.symptom_to_icu_norm)
            if np.random.random() >= icu_probability:   # recovers without critical illness
                lower_bound = max(0, infectious_end - self.incubation_period,
                                  confirmed - self.incubation_period)
                self.date_of_recovery = onset_day + self.draw_time_from_symptomatic_to_recovered(
                    lower_bound=lower_bound)
            else:
                # E92 (2026-10-08): ICU admission is no longer capped at the end of the
                # infectious period. With the corrected ~5-day infectious period that cap held
                # onset -> ICU at 1.8 days against Taiwan's 7.2 (median 5.5, n=40). Isolation
                # still precedes ICU (B52); transmission still ends with infectiousness.
                self.date_of_critically_ill = onset_day + \
                    self.draw_time_from_symptomatic_to_critically_ill_new(
                        lower_bound=0, upper_bound=None)
                earliest_end = max(self.infection_day + infectious_end,
                                   self.date_of_critically_ill)
                death_probability = self.age_adjusted_probability(
                    1 - self.critically_ill_to_recovered_transition_p, ICU_TO_DEATH_AGE_RR,
                    self.icu_to_death_norm)
                # E94: both outcomes are drawn from their distributions truncated at the
                # earliest possible day instead of clamped onto it. With ICU no longer capped
                # (E92) the clamp would put every death drawn before ICU on ICU + 1.
                if np.random.random() >= death_probability:
                    earliest_closure = max(earliest_end, self.infection_day + confirmed)
                    self.date_of_recovery = self.date_of_critically_ill + \
                        self.draw_time_from_critically_ill_to_recovered(
                            lower_bound=earliest_closure - self.date_of_critically_ill)
                else:
                    self.date_of_death = self.infection_day + \
                        self.draw_time_from_infection_to_death(
                            lower_bound=earliest_end + 1 - self.infection_day)

        if self.icu_infectious == 'shedding' and np.isfinite(self.date_of_critically_ill):
            self.replace_icu_post_onset_days()
        self.apply_icu_isolation()
        self.record_visits()
        self.natural_immunity_status = self.draw_natural_immunity_status()

        return (self.monitor_isolation_period, self.latent_period, self.incubation_period, self.infectious_period,
                self.date_of_critically_ill, self.date_of_recovery, self.date_of_death, self.positive_test_date)


def on_expected_grid(value: float) -> float:
    """Round to EXPECTED_CONTACT_GRID so that sums over cases are exact in any order (B55)."""
    return float(np.round(value * EXPECTED_CONTACT_GRID) / EXPECTED_CONTACT_GRID)


class Draw_contact_data:
    def __init__(self, attack_rate, social_data_object, course_of_disease_data_object,
                 previously_infected_list, population_size, vaccine_efficacy, vaccination_rate,
                 natural_immunity_status_list, overdispersion_rate, overdispersion_weight,
                 age_risk_ratios, age_p, layer_age_p=None, community_dispersion=None,
                 community_event=None, community_exponent=None, seed_rule=None,
                 group_infected=None, work_calendar=None, school_calendar=None,
                 hospital_rule=None, measures=None,
                 post_isolation_protection=HEALTH_CARE_POST_ISOLATION_PROTECTION):
        # B66: {'arrival_day', 'status'} for a seed case of the Taiwan first wave, else None.
        self.seed_rule = seed_rule
        # B99: {'admission', 'confirmed', 'rate'} for a first-wave seed in hospital before its
        # diagnosis (days from infection; rate None keeps the model's health care), else None.
        self.hospital_rule = hospital_rule
        # B75: work_calendar.WorkCalendar of the run, or None for a case at work every day.
        self.work_calendar = work_calendar
        # B106: measures.MeasuresTimeline of a first-wave run, or None for no measures factor.
        self.measures = measures
        # B106: factor on the health care infections after the isolation day (B23's 0.25).
        self.post_isolation_protection = float(post_isolation_protection)
        self.measures_clipped = 0
        # B77: school_calendar.SchoolCalendar of the run, or None for school open every day.
        self.school_calendar = school_calendar
        # B69: {layer: members of the case's shared group already infected, itself excluded}.
        self.group_infected = group_infected or {}
        self.group_blocked = {layer: set() for layer in SHARED_GROUP_LAYERS}
        self.course_of_disease_data_object = course_of_disease_data_object
        self.social_data_object = social_data_object
        self.attack_rate = attack_rate
        self.previously_infected_list = previously_infected_list
        self.population_size = population_size
        self.vaccine_efficacy = vaccine_efficacy
        self.vaccination_rate = vaccination_rate
        self.natural_immunity_status_list = natural_immunity_status_list
        # B17 / B27: one infectiousness-and-activity multiplier per CASE, not one lottery
        # per contact. A per-contact lottery is thinning, which can never make the offspring
        # distribution more dispersed than Poisson (finding E15); a per-case multiplier is
        # the standard individual-reproductive-number formulation (Lloyd-Smith 2005) and is
        # what produces superspreading. The same nu also scales the community contact count
        # (B27), so a highly infectious and highly social case is one and the same person
        # and the dispersion is not modelled twice.
        # P[35] is the Gamma shape k (variance 1/k); P[36] caps the multiplier so a single
        # case cannot get an absurd value. The draw is rescaled to mean 1 so the layer
        # attack rates keep their calibrated meaning.
        self.overdispersion_shape = max(float(overdispersion_rate), 1e-3)
        self.overdispersion_cap = max(float(overdispersion_weight), 1.0)
        self.infectiousness_multiplier = self.draw_infectiousness_multiplier()
        # The community contact COUNT gets its own dispersion, drawn independently. It used
        # to share nu with the attack rate, as B27 asked, so that a highly infectious case
        # was also a highly social one. The first Phase D run showed what that costs
        # (finding E35): the optimizer drove nu to its most dispersed setting, and because
        # exposure and infectiousness were then perfectly correlated, the realised attack
        # rate of the low-rate community layer was multiplied by E[nu^2]/E[nu] (5.47%
        # against a 0.2% anchor, 60% of all infections) while the high-rate household layer
        # was pushed the other way by the cap at 1 (3.24% against a 6.62% anchor). Keeping
        # the two draws separate leaves B27's heavy tail in the contact counts and B17's
        # individual infectiousness in the attack rate, without multiplying one by the other.
        self.community_dispersion = (None if community_dispersion is None
                                     else max(float(community_dispersion), 1e-3))
        # B62: with a community power-law exponent the count is drawn from that distribution
        # alone, so neither the Gamma activity of B27 nor a mass event of B54 is drawn.
        self.community_exponent = (None if community_exponent is None
                                   else float(community_exponent))
        if self.community_exponent is None:
            self.community_activity = self.draw_community_activity()
            # B54: dict from community_event_parameters(), or None for no mass events.
            self.community_event = community_event
        else:
            self.community_activity = None
            self.community_event = None
        self.age_risk_ratios = age_risk_ratios
        self.age_p = age_p
        if layer_age_p is None:
            layer_age_p = {name: age_p for name in LAYER_NAMES}
        self.layer_age_p = layer_age_p
        # Per-layer population-weighted mean risk ratio. The layer attack rates are
        # calibrated as all-age averages, while the age risk ratios are relative to the
        # 20-39 reference group, so applying them directly would move each layer's average
        # by sum(p_age * ra) (~1.4 with the literature values). Dividing by that weighted
        # mean keeps every layer at its calibrated average attack rate while preserving the
        # relative age structure -- the population mean is normalised to 1, the convention
        # used by OpenABM-Covid19. It is computed per layer because the layers now have
        # different age compositions.
        ratios = np.asarray(age_risk_ratios, dtype=float)
        self.age_risk_ratio_norm = {}
        for name in LAYER_NAMES:
            weights = np.asarray(self.layer_age_p[name], dtype=float)
            weights = weights / np.sum(weights)
            norm = float(np.sum(weights * ratios))
            self.age_risk_ratio_norm[name] = norm if np.isfinite(norm) and norm > 0 else 1.0

    def draw_infectiousness_multiplier(self):
        """Case-level multiplier nu ~ Gamma(k, 1/k), capped, rescaled to mean 1 (B17)."""
        nu = np.random.gamma(shape=self.overdispersion_shape,
                             scale=1.0 / self.overdispersion_shape)
        nu = min(nu, self.overdispersion_cap)
        return nu / _capped_gamma_mean(self.overdispersion_shape, self.overdispersion_cap)

    def draw_community_activity(self):
        """How socially active this case is, for the community contact count only (B27).

        Same Gamma(k, 1/k) form as the infectiousness multiplier but an independent draw
        with its own shape, so the community contact distribution can carry the heavy tail
        the Taiwan tracing records show without also multiplying the attack rate (E35).
        Falls back to the infectiousness multiplier when no shape is supplied, which keeps
        older parameter vectors working."""
        if self.community_dispersion is None:
            return self.infectiousness_multiplier
        return np.random.gamma(shape=self.community_dispersion,
                               scale=1.0 / self.community_dispersion)

    @ staticmethod
    def generate_logistic_contact_p(t, healthy_p, symptom_p, steepness, symptom_phase, width):
        # generate_logistic_contact_p: generate contact probability on day t
        #     healthy_p: Contact probability when healthy
        #     symptom_p: Contact probability when symptomatic
        #     steepness: Steepness of the logistic function
        #     symptom_phase: Phase relative to symptom-onset for symptomatic (days)
        #     width: Days different between symptom phase and normal phase
        normal_phase = symptom_phase + width
        logistic_p = healthy_p + (healthy_p-symptom_p) - (healthy_p-symptom_p)/(1+np.exp(-steepness*(
            t-symptom_phase))) - (healthy_p-symptom_p)/(1+np.exp(steepness*(t-normal_phase)))

        return (logistic_p)

    # def draw_social_contacts_each_day(self, social_size, p, steepness, symptom_phase, width):
    #     # p: [contact_p, contact_previous_day_p, healthy_p, symptom_p]
    #     isolation_period = self.course_of_disease_data_object.monitor_isolation_period
    #     contacts_number = np.random.binomial(n=social_size, p=p[0], size=1)[0]
    #     symptom_onset = self.course_of_disease_data_object.incubation_period

    #     if contacts_number > 0:
    #         contacts_matrix = np.zeros([contacts_number, isolation_period+1])
    #         for i in range(contacts_number):
    #             tmp = np.zeros(isolation_period+1)
    #             daily_p = np.zeros(isolation_period+1)
    #             if ~np.isnan(symptom_onset):  # symptomatic case
    #                 daily_p = self.generate_logistic_contact_p(
    #                     np.arange(isolation_period+1)-symptom_onset, p[2], p[3], steepness, symptom_phase, width)
    #             else:
    #                 daily_p[:] = np.array(p[2])

    #             normalized_daily_p = daily_p/np.sum(daily_p)
    #             index = random.choices(
    #                 np.arange(isolation_period+1), weights=normalized_daily_p)[0]
    #             # Assign 1 before daily contact draw for increasing efficiency
    #             tmp[index] = 1
    #             # Assign contacts each date
    #             for j in range(isolation_period+1):
    #                 if tmp[j] == 0:
    #                     if j > 0:
    #                         previous_contact_state = tmp[j-1]
    #                     else:
    #                         previous_contact_state = 0
    #                     # No contact in the previous day
    #                     if previous_contact_state == 0:
    #                         tmp[j] = np.random.binomial(
    #                             n=1, p=daily_p[j], size=1)
    #                     else:
    #                         tmp[j] = np.random.binomial(n=1, p=p[1], size=1)
    #             contacts_matrix[i, :] = tmp
    #     else:
    #         contacts_matrix = np.empty([0, isolation_period+1])

    #     return (contacts_matrix)

    # chatgpt optimized
    # def draw_social_contacts_each_day(self, social_size, p, steepness, symptom_phase, width):
    #     # p: [contact_p, contact_previous_day_p, healthy_p, symptom_p]
    #     isolation_period = self.course_of_disease_data_object.monitor_isolation_period
    #     contacts_number = np.random.binomial(n=social_size, p=p[0], size=1)[0]
    #     symptom_onset = self.course_of_disease_data_object.incubation_period

    #     if contacts_number > 0:
    #         daily_p = np.zeros(isolation_period+1)
    #         if not np.isnan(symptom_onset):  # symptomatic case
    #             daily_p = self.generate_logistic_contact_p(
    #                 np.arange(isolation_period+1)-symptom_onset, p[2], p[3], steepness, symptom_phase, width)
    #         else:
    #             daily_p[:] = np.array(p[2])

    #         normalized_daily_p = daily_p / np.sum(daily_p)

    #         indices = np.random.choice(
    #             np.arange(isolation_period+1), size=(contacts_number), p=normalized_daily_p)

    #         contacts_matrix = np.zeros((contacts_number, isolation_period+1))
    #         contacts_matrix[np.arange(contacts_number), indices] = 1
    #         for i in range(contacts_number):
    #             for j in range(isolation_period+1):
    #                 if contacts_matrix[i, j] == 0:
    #                     if j > 0:
    #                         previous_contact_state = contacts_matrix[i, j-1]
    #                     else:
    #                         previous_contact_state = 0

    #                     if previous_contact_state == 0:  # No contact in the previous day
    #                         contacts_matrix[i, j] = np.random.binomial(
    #                             n=1, p=daily_p[j], size=1)
    #                     else:
    #                         contacts_matrix[i, j] = np.random.binomial(
    #                             n=1, p=p[1], size=1)
    #     else:
    #         contacts_matrix = np.empty((0, isolation_period+1))

    #     return contacts_matrix

    @staticmethod
    def generate_first_contact_matrix(shape: tuple, daily_p: list):
        """
        Creates a boolean matrix representing first contact events across multiple simulations.
        
        Each row represents a single simulation, where True indicates the day of first contact.
        Uses a two-phase approach: first attempts natural probability-based assignment,
        then forces assignment for any remaining unassigned simulations.
        
        Parameters:
        -----------
        shape: Tuple of (num_simulations, num_days)
        daily_p: List of daily contact probabilities, length must equal num_days
            
        Returns:
        -------=
        np.ndarray: Boolean matrix where contacts_matrix[i,j] = True indicates
                simulation i had first contact on day j
        
        Example:
        --------
        shape = (1000, 14)  # 1000 simulations, 14 days
        daily_p = [0.3, 0.25, 0.2, ...]  # 14 probabilities
        result = generate_first_contact_matrix(shape, daily_p)
        """
        contacts_matrix = np.zeros(shape, dtype=bool)
        contacts_number = shape[0]
        isolation_period = shape[1]-1

        # Phase 1: Attempt natural probability-based assignment
        unassigned_contacts = []
        for i in range(contacts_number):
            first_contact = None
            for day in range(isolation_period+1):
                if np.random.random() < daily_p[day]:
                    first_contact = day
                    contacts_matrix[i, day] = True
                    break
            if first_contact is None:
                unassigned_contacts.append(i)

        # Phase 2: Force assignment for remaining simulations using normalized probabilities
        if unassigned_contacts:
            normalized_daily_p = daily_p / np.sum(daily_p)
            initial_contacts = np.random.choice(
                np.arange(isolation_period+1), 
                size=len(unassigned_contacts), 
                p=normalized_daily_p
            )
            contacts_matrix[unassigned_contacts, initial_contacts] = True

        return contacts_matrix


    # # Optimize by Claude3.5
    # def draw_social_contacts_each_day(self, social_size, p, steepness, symptom_phase, width):
    #     """
    #     Creates a boolean matrix representing social contact events each day across multiple individuals.

    #     Each row represents a single individual, where True indicates the day of contact.

    #     Parameters:
    #     -----------
    #     social_size: int
    #         Number of social contacts in the simulation
    #     p: list
    #         List of contact probabilities
    #     steepness: float
    #         Steepness of the logistic function
    #     symptom_phase: float
    #         Phase relative to symptom-onset for symptomatic (days)
    #     width: float
    #         Days different between symptom phase and normal phase

    #     Returns:
    #     -------=
    #     np.ndarray: Boolean matrix where contacts_matrix[i,j] = True indicates
    #             individual i had contact on day j
        

    #     """
    #     isolation_period = self.course_of_disease_data_object.monitor_isolation_period
    #     contacts_number = np.random.binomial(n=social_size, p=p[0], size=1)[0]

    #     if contacts_number == 0:
    #         return np.empty((0, isolation_period+1))

    #     symptom_onset = self.course_of_disease_data_object.incubation_period

    #     if np.isnan(symptom_onset):
    #         daily_p = np.full(isolation_period+1, p[2])
    #     else:
    #         daily_p = self.generate_logistic_contact_p(
    #             np.arange(isolation_period+1)-symptom_onset, p[2], p[3], steepness, symptom_phase, width)


    #     contacts_matrix= self.generate_first_contact_matrix((contacts_number, isolation_period+1), daily_p)

    #     # Vectorized operations for subsequent days
    #     for j in range(1, isolation_period+1):
    #         no_contact_mask = ~contacts_matrix[:, j]
    #         previous_contact = contacts_matrix[:, j-1]

    #         new_contacts = np.random.random(contacts_number) < np.where(
    #             previous_contact,
    #             p[1],  # probability if there was contact on the previous day
    #             # probability if there was no contact on the previous day
    #             daily_p[j]
    #         )

    #         contacts_matrix[no_contact_mask, j] = new_contacts[no_contact_mask]

    #     return contacts_matrix

    def layer_end_day(self, layer):
        """Last day of the contact window of a layer, counted from the day of infection.

        Every layer stops at isolation except health care (B23): an isolated or hospitalised
        patient keeps meeting staff, so its window runs on for
        HEALTH_CARE_POST_ISOLATION_DAYS more days, bounded only by death.

        B48 (E74): the window used to be bounded by recovery as well. date_of_recovery is the
        day the case is CLOSED (B28), so run 8 shortened onset-to-recovery from 23 to 8 days to
        cut the late health care contacts off -- trading case closure (18.6 d against 20-32)
        for the medical timing shares. The window no longer depends on the closure date."""
        course = self.course_of_disease_data_object
        isolation = int(course.monitor_isolation_period)
        if layer != 'health_care':
            return isolation
        window = isolation + HEALTH_CARE_POST_ISOLATION_DAYS
        if np.isfinite(course.date_of_death):
            follow_up = int(max(0, round(course.date_of_death - course.infection_day)))
            window = min(window, max(isolation, follow_up))
        return int(window)

    def daily_contact_p(self, p: Sequence[float], steepness: float, symptom_phase: float,
                        width: float, end_day: int) -> np.ndarray:
        """Daily contact probability of one layer on days 0..end_day.

        Args:
            p: The layer's [contact_p, contact_previous_day_p, healthy_p, symptom_p].
            steepness: Steepness of the logistic curve.
            symptom_phase: Offset of the curve from symptom onset, in days.
            width: Days between the healthy and the symptomatic phase.
            end_day: Last day of the layer's window, counted from infection.

        Returns:
            Constant healthy_p for an asymptomatic case, otherwise the logistic curve from
            healthy_p to symptom_p; length end_day + 1.
        """
        symptom_onset = self.course_of_disease_data_object.incubation_period
        if np.isnan(symptom_onset):
            return np.full(end_day+1, p[2])
        return self.generate_logistic_contact_p(
            np.arange(end_day+1)-symptom_onset, p[2], p[3], steepness, symptom_phase, width)

    def event_day_weights(self, p: Sequence[float], steepness: float, symptom_phase: float,
                          width: float, end_day: int) -> np.ndarray:
        """Probability that an event falls on each day 0..end_day (B54, B55).

        The municipality daily contact profile, normalised; uniform when it is zero on every
        day. Shared by the event draw and by the expected event contacts of the calibration.
        """
        daily_p = np.clip(self.daily_contact_p(p, steepness, symptom_phase, width, end_day),
                          0.0, None)
        total = np.sum(daily_p)
        return daily_p / total if total > 0 else np.full(end_day+1, 1.0 / (end_day+1))

    def draw_community_event_contacts(self, p: Sequence[float], steepness: float,
                                      symptom_phase: float, width: float, end_day: int,
                                      room: int) -> np.ndarray:
        """Draw the contacts of at most one mass event before isolation (B54).

        With probability community_event['probability'] the case attends one event whose
        size follows draw_event_size(). Everyone at the event is met once, on one day drawn
        from the layer's daily contact profile, so being symptomatic lowers the chance the
        event falls on that day exactly as it lowers ordinary contacts (B19).

        Args:
            p: The municipality layer's [contact_p, contact_previous_day_p, healthy_p,
                symptom_p], as for daily_contact_p().
            steepness: Steepness of the logistic curve.
            symptom_phase: Offset of the curve from symptom onset, in days.
            width: Days between the healthy and the symptomatic phase.
            end_day: Last day of the municipality window, counted from infection.
            room: People of the municipality not already drawn as ordinary contacts; caps
                the event size.

        Returns:
            Boolean matrix (contacts x end_day + 1), with no rows when there is no event.
        """
        no_event = np.zeros((0, end_day+1), dtype=bool)
        event = self.community_event
        # Probability 0 draws nothing, so a padded vector with no events reproduces the
        # pre-B54 random stream exactly.
        if (event is None or event['probability'] <= 0.0
                or np.random.random() >= event['probability']):
            return no_event
        size = min(draw_event_size(event['exponent'], event['min_size'], event['max_size']),
                   int(room))
        if size <= 0:
            return no_event
        weights = self.event_day_weights(p, steepness, symptom_phase, width, end_day)
        day = np.random.choice(end_day+1, p=weights)
        contacts = np.zeros((size, end_day+1), dtype=bool)
        contacts[:, day] = True
        return contacts

    def draw_social_contacts_each_day(self, social_size, p, steepness, symptom_phase, width,
                                      end_day=None, contacts_number=None):
        """
        Simulates daily social contact patterns with dynamic probability adjustments.
        
        Generates a contact matrix where each row represents an individual's contact pattern
        over time, accounting for symptom onset, previous contacts, and isolation periods.
        
        Parameters:
        -----------
        social_size: Maximum number of potential social contacts
        p: Contact probability list
        steepness: Rate of probability change in logistic function
        symptom_phase: Time offset relative to symptom onset (days)
        width: Duration between symptom and normal phases (days)
        
        Returns:
        --------
        np.ndarray: Boolean matrix (num_contacts x num_days) where True indicates
                contact occurred on that day
        """
        isolation_period = (self.course_of_disease_data_object.monitor_isolation_period
                            if end_day is None else int(end_day))
        if contacts_number is None:
            contacts_number = np.random.binomial(n=social_size, p=p[0], size=1)[0]

        # Early return if no contacts sampled
        if contacts_number == 0:
            return np.empty((0, isolation_period+1))

        daily_p = self.daily_contact_p(p, steepness, symptom_phase, width, isolation_period)

        # Initialize contact matrix with first day probabilities
        contacts_matrix = self.generate_first_contact_matrix(
            (contacts_number, isolation_period+1),
            daily_p
        )

        # Simulate subsequent days using conditional probabilities
        for j in range(1, isolation_period+1):
            no_contact_mask = ~contacts_matrix[:, j]
            previous_contact = contacts_matrix[:, j-1]

            # Determine contact probabilities based on previous day's status
            new_contacts = np.random.random(contacts_number) < np.where(
                previous_contact,
                p[1],       # Higher probability if contact yesterday
                daily_p[j]  # Base probability if no contact yesterday
            )

            # Update only for individuals without contact yet today
            contacts_matrix[no_contact_mask, j] = new_contacts[no_contact_mask]

        return contacts_matrix

    def draw_contacts_each_day(self, P):
        """Draw the contact matrix of every layer for this case.

        Phase D changes:
        * B19 (a): school, workplace and municipality cannot have a HIGHER daily contact
          probability after symptom onset than before it, so the symptomatic probability is
          clamped to the healthy one. Household and health care are exempt: a sick person
          does stay home with the family and does go to a clinic.
        * B23: the health care window runs past isolation (see layer_end_day).
        * B27: the number of community contacts no longer comes from Binomial(city
          population, p) -- which made a Taipei case meet 12x more people than a Taitung one
          (finding E4) and produced no heavy tail. It is now Poisson(nu * lambda), where
          lambda = P[28] is the mean number of distinct community contacts per case and nu
          is this case's activity multiplier, giving the Gamma-Poisson (negative binomial)
          shape seen in the Taiwan tracing records.
        """
        self.layer_windows = {layer: self.layer_end_day(layer) for layer in LAYER_NAMES}

        # Household
        social_size = self.social_data_object.household_size
        contact_p, contact_previous_day_p, healthy_p, symptom_p = P[0], P[1], P[2], P[3]
        p = [contact_p, contact_previous_day_p, healthy_p, symptom_p]
        steepness, symptom_phase, recover_phase = P[4], P[5], P[6]
        self.household_contacts_matrix = self.draw_social_contacts_each_day(
            social_size, p, steepness, symptom_phase, recover_phase,
            end_day=self.layer_windows['household'])

        # School class
        social_size = self.social_data_object.school_class_size
        contact_p, contact_previous_day_p, healthy_p, symptom_p = P[7], P[8], P[9], P[10]
        p = [contact_p, contact_previous_day_p, healthy_p, min(symptom_p, healthy_p)]
        steepness, symptom_phase, recover_phase = P[11], P[12], P[13]
        self.school_class_contacts_matrix = self.draw_social_contacts_each_day(
            social_size, p, steepness, symptom_phase, recover_phase,
            end_day=self.layer_windows['school'])

        # Workplace
        social_size = self.social_data_object.work_group_size
        contact_p, contact_previous_day_p, healthy_p, symptom_p = P[14], P[15], P[16], P[17]
        p = [contact_p, contact_previous_day_p, healthy_p, min(symptom_p, healthy_p)]
        steepness, symptom_phase, recover_phase = P[18], P[19], P[20]
        self.workplace_contacts_matrix = self.draw_social_contacts_each_day(
            social_size, p, steepness, symptom_phase, recover_phase,
            end_day=self.layer_windows['workplace'])

        # Health care
        social_size = self.social_data_object.clinic_size
        contact_p, contact_previous_day_p, healthy_p, symptom_p = P[21], P[22], P[23], P[24]
        p = [contact_p, contact_previous_day_p, healthy_p, symptom_p]
        steepness, symptom_phase, recover_phase = P[25], P[26], P[27]
        course = self.course_of_disease_data_object
        if getattr(course, 'hospital_visits', None) is None:
            self.health_care_contacts_matrix = self.draw_social_contacts_each_day(
                social_size, p, steepness, symptom_phase, recover_phase,
                end_day=self.layer_windows['health_care'])
        else:
            # B103: the same number of contacts, met on the visit days and in hospital.
            self.health_care_contacts_matrix = assign_health_care_days(
                np.random.binomial(n=social_size, p=contact_p), course.visit_days,
                course.monitor_isolation_period, self.layer_windows['health_care'],
                course.visit_rng, visit_weight=hospital_visit_day_weight(P),
                **({'repeat_p': P[22], 'repeat_rng': course.ward_rng, 'repeat_mode': mode}
                   if (mode := hospital_repeat_mode(P)) is not None else {}))

        # Municipality (community)
        contact_p, contact_previous_day_p, healthy_p, symptom_p = P[28], P[29], P[30], P[31]
        p = [contact_p, contact_previous_day_p, healthy_p, min(symptom_p, healthy_p)]
        steepness, symptom_phase, recover_phase = P[32], P[33], P[34]
        if self.community_exponent is None:
            community_contacts = np.random.poisson(
                max(contact_p, 0.0) * self.community_activity)
        else:
            # B62: one scale-free count per case; P[28] is the shift s.
            community_contacts = draw_community_contact_count(self.community_exponent, contact_p)
        community_contacts = int(min(community_contacts,
                                     self.social_data_object.municipality_size))
        self.municipality_contacts_matrix = self.draw_social_contacts_each_day(
            None, p, steepness, symptom_phase, recover_phase,
            end_day=self.layer_windows['municipality'], contacts_number=community_contacts)
        # B54: event contacts go after the ordinary ones, flagged by municipality_event_mask
        # so the infection loop can apply the event risk ratio. Without event parameters
        # nothing is drawn and the mask is never set, which keeps the random stream, and so
        # every pre-B54 result, unchanged.
        if self.community_event is not None:
            event_contacts = self.draw_community_event_contacts(
                p, steepness, symptom_phase, recover_phase, self.layer_windows['municipality'],
                self.social_data_object.municipality_size - community_contacts)
            ordinary = self.municipality_contacts_matrix
            if event_contacts.shape[0] > 0:
                self.municipality_contacts_matrix = (
                    event_contacts if ordinary.shape[0] == 0
                    else np.vstack([ordinary, event_contacts.astype(ordinary.dtype)]))
            self.municipality_event_mask = np.concatenate(
                [np.zeros(ordinary.shape[0], dtype=bool),
                 np.ones(event_contacts.shape[0], dtype=bool)])
            # B55: the expected event contacts on each day, P[199] x E[min(S, room)] x the
            # event-day weights. The calibration bins these instead of the sampled event
            # contacts; computing them draws no random number.
            event = self.community_event
            room = self.social_data_object.municipality_size - community_contacts
            expected = (
                event['probability']
                * expected_event_size(event['exponent'], event['min_size'], event['max_size'], room)
                * self.event_day_weights(p, steepness, symptom_phase, recover_phase,
                                         self.layer_windows['municipality']))
            # Rounded to multiples of 2**-20 contacts, so every sum of these in the Cheng bins is
            # exact and the two objective implementations, which add the cases in a different
            # order, still agree bit for bit (E65). The rounding is below 1e-6 contacts a day.
            self.municipality_event_expected_contacts = (
                np.round(expected * EXPECTED_CONTACT_GRID) / EXPECTED_CONTACT_GRID)

    def draw_from_previously_infected_set(self):
        if self.population_size > 0:
            previously_infection_status = random.choices([True, False], weights=[
                len(self.previously_infected_list) /
                (len(self.previously_infected_list)+self.population_size),
                1-len(self.previously_infected_list)/(len(self.previously_infected_list)+self.population_size)])[0]
        else:
            previously_infection_status = True

        return (previously_infection_status)

    def draw_vaccination_status(self):
        vaccination_status = random.choices(
            [True, False], weights=[self.vaccination_rate, 1-self.vaccination_rate])[0]

        return (vaccination_status)
    
    def calculate_daily_secondary_attack_rate(self):
        """Daily attack rate of every layer, indexed by days since infection.

        Phase D changes:
        * each layer is cut to its own window (health care runs past isolation, B23) and the
          days after isolation carry the PPE protection factor;
        * the whole profile is scaled by this case's infectiousness multiplier nu (B17), so
          the dispersion of the offspring distribution comes from case-to-case variation
          instead of a per-contact lottery.
        Returns a dict keyed by layer name.
        """
        infectious_period = self.course_of_disease_data_object.infectious_period
        incubation_period = self.course_of_disease_data_object.incubation_period
        latent_period = self.course_of_disease_data_object.latent_period
        isolation = int(self.course_of_disease_data_object.monitor_isolation_period)
        windows = getattr(self, 'layer_windows',
                          {layer: isolation for layer in LAYER_NAMES})
        profiles = {}
        for layer in LAYER_NAMES:
            attack_rate = self.attack_rate[f'{layer}_attack_rate']
            if np.isnan(incubation_period):  # Asymptomatic case
                attack_rate_index = np.round(np.linspace(0, 24, infectious_period+1))
                adjusted_attack_rate = attack_rate[np.int32(attack_rate_index)]
            else:  # Symptomatic case
                attack_rate_index = np.round(
                    np.linspace(0, 14, incubation_period-latent_period+1))
                attack_rate_index = np.append(attack_rate_index,
                                              np.round(np.linspace(15, 24, latent_period+infectious_period-incubation_period)))
                adjusted_attack_rate = attack_rate[np.int32(attack_rate_index)]

            adjusted_attack_rate = np.append(
                np.zeros(latent_period), adjusted_attack_rate)
            end_day = int(windows[layer])
            if len(adjusted_attack_rate) < end_day + 1:
                adjusted_attack_rate = np.append(
                    adjusted_attack_rate, np.zeros(end_day + 1 - len(adjusted_attack_rate)))
            else:
                adjusted_attack_rate = adjusted_attack_rate[0:end_day+1]

            if layer == 'health_care' and end_day > isolation:
                adjusted_attack_rate[isolation+1:] *= getattr(
                    self, 'post_isolation_protection', HEALTH_CARE_POST_ISOLATION_PROTECTION)

            profiles[layer] = adjusted_attack_rate * self.infectiousness_multiplier

        return profiles

    def expected_outcomes(self) -> dict[str, float]:
        """Expected infections per layer, and the municipality's expected contacts (E95).

        The objective's infections per index case and per-contact attack rates used to count
        realised infections, a Bernoulli draw per contact on top of the infection probability.
        With about 0.03 community infections per index case, 300 index cases realise about
        nine, and that count alone moved the objective by a standard deviation of 12.9. The
        sums of the per-contact infection probabilities (E38) give the same expectation
        without that draw. In the municipality layer the sampled event rows are replaced by
        the expected event contacts and infections of B55, so whether an event happened to be
        drawn does not move the objective either. Every value is put on EXPECTED_CONTACT_GRID
        so the two objective implementations sum them to the same bits.

        The expected event terms (B55) assume the full event is met and ignore prior immunity
        and the per-contact age clip. That is exact for the objective, which simulates one
        index case in the whole Taiwan population with vaccination locked at 0 (P[68]), but
        not for the small-population modes, where the municipality loop can stop early.

        Returns:
            expected_infections_<layer> for the five layers and expected_contacts_municipality.
        """
        out = {
            f'expected_infections_{layer}': on_expected_grid(
                getattr(self, f'{layer}_expected_infections', 0.0))
            for layer in ('household', 'school', 'workplace', 'health_care')
        }
        infections = float(getattr(self, 'municipality_ordinary_expected_infections', 0.0))
        contacts = float(getattr(self, 'municipality_ordinary_candidates', 0))
        event_contacts = getattr(self, 'municipality_event_expected_contacts', None)
        event_infections = getattr(self, 'municipality_event_expected_infections', None)
        if event_contacts is not None:
            contacts += float(np.sum(event_contacts))
        if event_infections is not None:
            infections += float(np.sum(event_infections))
        out['expected_infections_municipality'] = on_expected_grid(infections)
        out['expected_contacts_municipality'] = on_expected_grid(contacts)
        return out

    def draw_infection_status(self, adjusted_attack_rate, contact_day_vector, natural_immunity_status,
                              vaccine_status, secondary_contact_age, layer='household'):
        """Whether this contact gets infected, and on which day.

        The per-contact overdispersion lottery was removed in Phase D (B17): drawing an
        independent multiplier for every contact is thinning, which cannot raise the
        variance-to-mean ratio of the offspring count above 1, so it could never produce
        superspreading (finding E15). The multiplier now sits on the case and has already
        been applied to adjusted_attack_rate.
        """
        # Early return if immune
        if natural_immunity_status or vaccine_status:
            self.last_infection_probability = 0.0
            return False, np.zeros_like(contact_day_vector)

        age_adjusted_attack_rate = self.calculate_age_adjusted_secondary_attack_rate(
            secondary_contact_age, adjusted_attack_rate, layer)
        infection_probs = age_adjusted_attack_rate * contact_day_vector

        # The probability that this contact is infected on ANY of its contact days. Counting
        # realised infections is a Bernoulli draw on top of it, and with a case-level
        # infectiousness multiplier the realisations cluster so hard that 100 simulations
        # cannot estimate a layer's attack rate (finding E38). Recording the probability
        # itself gives the same quantity without that noise.
        self.last_infection_probability = float(1.0 - np.prod(1.0 - np.clip(infection_probs, 0.0, 1.0)))

        random_numbers = np.random.random(len(contact_day_vector))
        infection_days = random_numbers < infection_probs
        first_infection_day = np.argmax(infection_days)

        if first_infection_day < len(contact_day_vector) and infection_days[first_infection_day]:
            effective_contacts_vector = np.zeros_like(contact_day_vector)
            effective_contacts_vector[first_infection_day] = 1
            return True, effective_contacts_vector
        return False, np.zeros_like(contact_day_vector)

    def calculate_age_adjusted_secondary_attack_rate(self, secondary_contact_age, adjusted_attack_rate,
                                                     layer='household'):
        age_adjusted_attack_rate = (self.age_risk_ratios[secondary_contact_age] /
                                    self.age_risk_ratio_norm[layer]) * adjusted_attack_rate
        age_adjusted_attack_rate[age_adjusted_attack_rate > 1] = 1

        return (age_adjusted_attack_rate)

    def apply_seed_rule(self):
        """Restrict a first-wave seed's contacts to what its own record allows (B66).

        A seed imported from abroad meets nobody in Taiwan before the day it arrives
        (arrival_day, counted from infection). After that its status, taken from how the case was
        detected in the Taiwan case data, decides which layers it meets: 'community' every layer;
        'quarantine' (detected during home quarantine) every layer but health care, its
        infection probabilities being multiplied by the quarantine breach probability in
        draw_contact_data (B74); 'airport' (detected by airport screening, isolated on arrival)
        nobody. Contact days outside that are removed, and a contact left without any day is
        dropped, so it is neither a candidate contact nor an infection. The layers' own windows
        still end at isolation.

        B68: health care is closed to both, because a person in home quarantine could see a
        doctor only through the health department, by its transport, at a designated hospital
        whose staff wore the protection for the route of transmission (Taiwan CDC, 居家隔離或檢疫者
        接受醫療照護時之感染管制措施, 2020-03-03); none of the 122 quarantined imported cases of the
        data infected anyone in health care.

        B73: a 'community' seed with a quarantine_from_day (recalled into home quarantine on
        2020-03-18) loses its health-care contacts from that day on; its infection probabilities
        from that day are multiplied by the breach probability in draw_contact_data.
        """
        allowed = {'community': LAYER_NAMES,
                   'quarantine': tuple(layer for layer in LAYER_NAMES if layer != 'health_care'),
                   'airport': ()}[self.seed_rule['status']]
        arrival = max(int(self.seed_rule['arrival_day']), 0)
        recall = self.seed_rule.get('quarantine_from_day')
        attributes = {'household': 'household_contacts_matrix',
                      'school': 'school_class_contacts_matrix',
                      'workplace': 'workplace_contacts_matrix',
                      'health_care': 'health_care_contacts_matrix',
                      'municipality': 'municipality_contacts_matrix'}
        for layer, attribute in attributes.items():
            matrix = np.array(getattr(self, attribute), dtype=bool)
            if matrix.ndim != 2 or matrix.shape[0] == 0:
                continue
            if layer in allowed:
                matrix[:, :arrival] = False
                if layer == 'health_care' and recall is not None:
                    matrix[:, max(recall, 0):] = False
            else:
                matrix[:, :] = False
            keep = matrix.any(axis=1)
            setattr(self, attribute, matrix[keep])
            if layer == 'municipality' and getattr(self, 'municipality_event_mask', None) is not None:
                self.municipality_event_mask = self.municipality_event_mask[keep]

    def apply_hospital_rule(self):
        """A seed in hospital before its diagnosis meets the ward, not the outside (B99).

        Between admission and confirmation (days from infection, admission included,
        confirmation excluded) the case meets nobody at home, school, work or in the community,
        and its clinic contacts of those days are replaced by ward contacts: Poisson(rate) per
        day, each a person met on that day only. The days before confirmation carry no
        protection factor; from confirmation the usual isolation rules apply. A rate of None
        only stops the outside contacts (the control). A contact left without any day is
        dropped, as apply_seed_rule() does.

        Raises:
            ValueError: A stay without any day, or a negative rate.
        """
        rule = self.hospital_rule
        start, end, rate = int(rule['admission']), int(rule['confirmed']), rule['rate']
        if end <= max(start, 0):
            raise ValueError(f'hospital stay {start}-{end} has no day before confirmation')
        if rate is not None and rate < 0:
            raise ValueError(f'ward contact rate must be non-negative, got {rate}')
        start = max(start, 0)
        attributes = {'household': 'household_contacts_matrix',
                      'school': 'school_class_contacts_matrix',
                      'workplace': 'workplace_contacts_matrix',
                      'health_care': 'health_care_contacts_matrix',
                      'municipality': 'municipality_contacts_matrix'}
        for layer, attribute in attributes.items():
            if layer == 'health_care' and rate is None:
                continue
            matrix = np.array(getattr(self, attribute), dtype=bool)
            if matrix.ndim != 2:
                continue
            matrix[:, start:end] = False
            keep = matrix.any(axis=1)
            matrix = matrix[keep]
            mask = getattr(self, 'municipality_event_mask', None)
            if layer == 'municipality' and mask is not None:
                self.municipality_event_mask = mask[keep]
            if layer == 'health_care':
                days = np.arange(start, min(end, matrix.shape[1]))
                counts = np.random.poisson(rate, size=len(days))
                ward = np.zeros((int(counts.sum()), matrix.shape[1]), dtype=bool)
                ward[np.arange(ward.shape[0]), np.repeat(days, counts)] = True
                matrix = np.vstack([matrix, ward])
            setattr(self, attribute, matrix)

    def apply_shared_group(self):
        """Mark the contacts that are group members already infected (B69).

        A case infected in its household, school class or work group belongs to its infector's
        group (data_synthesis_main gives it the same size), so some of the members it meets are
        already infected: the infector and the others infected in that group so far. The met
        members are a random subset of the group, so the number of infected ones among them is
        hypergeometric; those contacts are still met and counted but cannot be infected again.
        Draws random numbers only for such a case, so an index case is unchanged.
        """
        attributes = {'household': ('household_contacts_matrix', 'household_size'),
                      'school': ('school_class_contacts_matrix', 'school_class_size'),
                      'workplace': ('workplace_contacts_matrix', 'work_group_size')}
        for layer, infected in self.group_infected.items():
            matrix_name, size_name = attributes[layer]
            met = np.asarray(getattr(self, matrix_name)).shape[0]
            members = int(getattr(self.social_data_object, size_name))
            infected = int(min(infected, members))
            if met == 0 or infected <= 0:
                continue
            blocked = np.random.hypergeometric(infected, members - infected, min(met, members))
            self.group_blocked[layer] = set(np.random.choice(met, size=blocked, replace=False).tolist())

    def apply_work_calendar(self):
        """Remove the coworker contacts of the days this case is off work (B75).

        work_calendar draws, for each day of the workplace window counted from the infection
        day, whether the case is at work (day of the week and 2020 holidays). Only the case's own
        attendance is drawn: Fu 2010's contacts on a day at work already reflect absent
        coworkers. A coworker met only on days off is dropped, as apply_seed_rule() does.
        """
        matrix = np.array(self.workplace_contacts_matrix, dtype=bool)
        infection_day = int(round(float(self.course_of_disease_data_object.infection_day)))
        self.workplace_at_work = self.work_calendar.at_work(infection_day, matrix.shape[1])
        matrix[:, ~self.workplace_at_work] = False
        self.workplace_contacts_matrix = matrix[matrix.any(axis=1)]

    def apply_school_calendar(self):
        """Remove the classmate contacts of the days school is closed (B77).

        The whole class attends on a school day and nobody on a day without school (professor,
        2026-10-27), so there is no attendance draw: school_calendar gives the open days of the
        school window counted from the infection day. A classmate met only on closed days is
        dropped, as apply_work_calendar() does.
        """
        matrix = np.array(self.school_class_contacts_matrix, dtype=bool)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            return
        infection_day = int(round(float(self.course_of_disease_data_object.infection_day)))
        matrix[:, ~self.school_calendar.open_days(infection_day, matrix.shape[1])] = False
        self.school_class_contacts_matrix = matrix[matrix.any(axis=1)]

    def apply_measures(self, profiles):
        """Scale the daily attack rates up to the isolation day by the measures factor (B106).

        The factor goes by the calendar date of each contact day; the days after isolation (the
        health care contacts of B23) keep their own protection. measures_clipped counts the
        scaled daily rates above 1, which the infection draw treats as certain infection.
        """
        infection_day = int(round(float(self.course_of_disease_data_object.infection_day)))
        isolation = int(self.course_of_disease_data_object.monitor_isolation_period)
        scaled = {}
        for layer, rate in profiles.items():
            rate = np.array(rate, dtype=float)
            n = min(len(rate), isolation + 1)
            rate[:n] *= self.measures.factors(infection_day, n)
            self.measures_clipped += int((rate > 1.0).sum())
            scaled[layer] = rate
        return scaled

    def draw_contact_data(self, P):
        self.draw_contacts_each_day(P)
        if self.work_calendar is not None:
            self.apply_work_calendar()
        if self.school_calendar is not None:
            self.apply_school_calendar()
        if self.seed_rule is not None:
            self.apply_seed_rule()
        if self.hospital_rule is not None:
            self.apply_hospital_rule()
        if self.group_infected:
            self.apply_shared_group()
        attack_rate_profiles = self.calculate_daily_secondary_attack_rate()
        if self.seed_rule is not None and self.seed_rule['status'] == 'quarantine':
            attack_rate_profiles = {layer: rate * self.seed_rule['breach']  # B74
                                    for layer, rate in attack_rate_profiles.items()}
        elif self.seed_rule is not None and self.seed_rule['status'] == 'community':
            # B78 option C: an imported seed living in the community has its infection
            # probabilities multiplied by the imported transmission factor (1.0 = off). B73: from
            # the day a recalled seed enters home quarantine the breach probability applies.
            imported = (self.seed_rule.get('imported_factor', 1.0)
                        if self.seed_rule.get('seed_type') == 'imported' else 1.0)
            recall = self.seed_rule.get('quarantine_from_day')
            if imported != 1.0 or recall is not None:
                factor = {}
                for layer, rate in attack_rate_profiles.items():
                    factor[layer] = np.full(len(rate), float(imported))
                    if recall is not None:
                        factor[layer][max(int(recall), 0):] = self.seed_rule['breach']
                attack_rate_profiles = {layer: rate * factor[layer]
                                        for layer, rate in attack_rate_profiles.items()}
        if self.measures is not None:
            attack_rate_profiles = self.apply_measures(attack_rate_profiles)
        household_attack_rate = attack_rate_profiles['household']
        school_attack_rate = attack_rate_profiles['school']
        workplace_attack_rate = attack_rate_profiles['workplace']
        health_care_attack_rate = attack_rate_profiles['health_care']
        municipality_attack_rate = attack_rate_profiles['municipality']
        expected_contacts = getattr(self, 'municipality_event_expected_contacts', None)
        if expected_contacts is not None:
            # B55: the expected infections among the expected event contacts, so the Cheng
            # attack rate divides expected infections by expected contacts. An event contact is
            # met on one day, where its infection probability is that day's municipality rate
            # times the event ratio; the contact-age factor averages to 1 by construction
            # (age_risk_ratio_norm), and prior immunity is ignored.
            rate = np.zeros(len(expected_contacts))
            days = min(len(rate), len(municipality_attack_rate))
            rate[:days] = np.clip(municipality_attack_rate[:days]
                                  * self.community_event['risk_ratio'], 0.0, 1.0)
            self.municipality_event_expected_infections = (
                np.round(expected_contacts * rate * EXPECTED_CONTACT_GRID) / EXPECTED_CONTACT_GRID)

        self.household_previously_infected_index_list = np.array([])
        self.school_previously_infected_index_list = np.array([])
        self.workplace_previously_infected_index_list = np.array([])
        self.health_care_previously_infected_index_list = np.array([])
        self.municipality_previously_infected_index_list = np.array([])

        # Household
        self.household_effective_contacts = []
        # Sum of the per-contact infection probabilities: the expected number of
        # infections in this layer, a low-variance version of the realised count (E38).
        self.household_expected_infections = 0.0
        self.household_effective_contacts_infection_time = []
        self.household_secondary_contact_ages = []
        self.household_contact_ages = []
        if np.sum(self.household_contacts_matrix) > 0:
            for index, row in enumerate(self.household_contacts_matrix):
                if self.population_size > 0:
                    previously_infection_status = self.draw_from_previously_infected_set()
                    if previously_infection_status:
                        # Pop one from infected set
                        np.random.shuffle(self.previously_infected_list)
                        # pop one
                        case_id = int(self.previously_infected_list[0])
                        self.household_previously_infected_index_list = np.append(
                            self.household_previously_infected_index_list, case_id)
                        natural_immunity_status = self.natural_immunity_status_list[case_id-1]
                    else:
                        self.household_previously_infected_index_list = np.append(
                            self.household_previously_infected_index_list, np.nan)
                        natural_immunity_status = False
                    vaccination_status = self.draw_vaccination_status()
                    if index in self.group_blocked['household']:
                        natural_immunity_status = True  # B69: already infected
                    secondary_contact_age = random.choices(
                        np.arange(100+1), weights=self.layer_age_p['household'])[0]
                    self.household_contact_ages.append(secondary_contact_age)
                    infection_status, effective_contacts_vector = self.draw_infection_status(
                        household_attack_rate, row, natural_immunity_status, vaccination_status, secondary_contact_age,
                        'household')
                    self.household_expected_infections += self.last_infection_probability
                    if infection_status == True:
                        self.household_effective_contacts.append(1)
                        self.household_effective_contacts_infection_time.append(
                            np.where(effective_contacts_vector == 1)[0][0])
                        self.household_secondary_contact_ages.append(
                            secondary_contact_age)
                        if previously_infection_status == True:
                            # Pop one from infected set
                            self.previously_infected_list = self.previously_infected_list[1::]
                        else:
                            # Pop one from population set
                            self.population_size -= 1
                    else:
                        self.household_effective_contacts.append(0)
                        self.household_effective_contacts_infection_time.append(
                            np.nan)
                        self.household_secondary_contact_ages.append(np.nan)
                else:
                    break

        # School
        self.school_effective_contacts = []
        # Sum of the per-contact infection probabilities: the expected number of
        # infections in this layer, a low-variance version of the realised count (E38).
        self.school_expected_infections = 0.0
        self.school_effective_contacts_infection_time = []
        self.school_secondary_contact_ages = []
        self.school_contact_ages = []
        if np.sum(self.school_class_contacts_matrix) > 0:
            for index, row in enumerate(self.school_class_contacts_matrix):
                if self.population_size > 0:
                    previously_infection_status = self.draw_from_previously_infected_set()
                    if previously_infection_status == True:
                        # Pop one from infected set
                        np.random.shuffle(self.previously_infected_list)
                        # pop one
                        case_id = int(self.previously_infected_list[0])
                        self.school_previously_infected_index_list = np.append(
                            self.school_previously_infected_index_list, case_id)
                        natural_immunity_status = self.natural_immunity_status_list[case_id-1]
                    else:
                        # Pop one from population set
                        self.school_previously_infected_index_list = np.append(
                            self.school_previously_infected_index_list, np.nan)
                        natural_immunity_status = False
                    vaccination_status = self.draw_vaccination_status()
                    if index in self.group_blocked['school']:
                        natural_immunity_status = True  # B69: already infected
                    secondary_contact_age = random.choices(
                        np.arange(100+1), weights=self.layer_age_p['school'])[0]
                    self.school_contact_ages.append(secondary_contact_age)
                    infection_status, effective_contacts_vector = self.draw_infection_status(
                        school_attack_rate, row, natural_immunity_status, vaccination_status, secondary_contact_age,
                        'school')
                    self.school_expected_infections += self.last_infection_probability
                    if infection_status == True:
                        self.school_effective_contacts.append(1)
                        self.school_effective_contacts_infection_time.append(
                            np.where(effective_contacts_vector == 1)[0][0])
                        self.school_secondary_contact_ages.append(
                            secondary_contact_age)
                        if previously_infection_status == True:
                            self.previously_infected_list = self.previously_infected_list[1::]
                        else:
                            self.population_size -= 1
                    else:
                        self.school_effective_contacts.append(0)
                        self.school_effective_contacts_infection_time.append(
                            np.nan)
                        self.school_secondary_contact_ages.append(np.nan)
                else:
                    break

        # Workplace
        self.workplace_effective_contacts = []
        # Sum of the per-contact infection probabilities: the expected number of
        # infections in this layer, a low-variance version of the realised count (E38).
        self.workplace_expected_infections = 0.0
        self.workplace_effective_contacts_infection_time = []
        self.workplace_secondary_contact_ages = []
        self.workplace_contact_ages = []
        if np.sum(self.workplace_contacts_matrix) > 0:
            for index, row in enumerate(self.workplace_contacts_matrix):
                if self.population_size > 0:
                    previously_infection_status = self.draw_from_previously_infected_set()
                    if previously_infection_status == True:
                        # Pop one from infected set
                        np.random.shuffle(self.previously_infected_list)
                        # pop one
                        case_id = int(self.previously_infected_list[0])
                        self.workplace_previously_infected_index_list = np.append(
                            self.workplace_previously_infected_index_list, case_id)
                        natural_immunity_status = self.natural_immunity_status_list[case_id-1]
                    else:
                        # Pop one from population set
                        self.workplace_previously_infected_index_list = np.append(
                            self.workplace_previously_infected_index_list, np.nan)
                        natural_immunity_status = False
                    vaccination_status = self.draw_vaccination_status()
                    if index in self.group_blocked['workplace']:
                        natural_immunity_status = True  # B69: already infected
                    secondary_contact_age = random.choices(
                        np.arange(100+1), weights=self.layer_age_p['workplace'])[0]
                    self.workplace_contact_ages.append(secondary_contact_age)
                    infection_status, effective_contacts_vector = self.draw_infection_status(
                        workplace_attack_rate, row, natural_immunity_status, vaccination_status, secondary_contact_age,
                        'workplace')
                    self.workplace_expected_infections += self.last_infection_probability
                    if infection_status == True:
                        self.workplace_effective_contacts.append(1)
                        self.workplace_effective_contacts_infection_time.append(
                            np.where(effective_contacts_vector == 1)[0][0])
                        self.workplace_secondary_contact_ages.append(
                            secondary_contact_age)
                        if previously_infection_status == True:
                            self.previously_infected_list = self.previously_infected_list[1::]
                        else:
                            self.population_size -= 1
                    else:
                        self.workplace_effective_contacts.append(0)
                        self.workplace_effective_contacts_infection_time.append(
                            np.nan)
                        self.workplace_secondary_contact_ages.append(np.nan)
                else:
                    break

        # Health care
        self.health_care_effective_contacts = []
        # Sum of the per-contact infection probabilities: the expected number of
        # infections in this layer, a low-variance version of the realised count (E38).
        self.health_care_expected_infections = 0.0
        self.health_care_effective_contacts_infection_time = []
        self.health_care_secondary_contact_ages = []
        self.health_care_contact_ages = []
        if np.sum(self.health_care_contacts_matrix) > 0:
            for index, row in enumerate(self.health_care_contacts_matrix):
                if self.population_size > 0:
                    previously_infection_status = self.draw_from_previously_infected_set()
                    if previously_infection_status == True:
                        # Pop one from infected set
                        np.random.shuffle(self.previously_infected_list)
                        # pop one
                        case_id = int(self.previously_infected_list[0])
                        self.health_care_previously_infected_index_list = np.append(
                            self.health_care_previously_infected_index_list, case_id)
                        natural_immunity_status = self.natural_immunity_status_list[case_id-1]
                    else:
                        # Pop one from population set
                        self.health_care_previously_infected_index_list = np.append(
                            self.health_care_previously_infected_index_list, np.nan)
                        natural_immunity_status = False
                    vaccination_status = self.draw_vaccination_status()
                    secondary_contact_age = random.choices(
                        np.arange(100+1), weights=self.layer_age_p['health_care'])[0]
                    self.health_care_contact_ages.append(secondary_contact_age)
                    infection_status, effective_contacts_vector = self.draw_infection_status(
                        health_care_attack_rate, row, natural_immunity_status, vaccination_status, secondary_contact_age,
                        'health_care')
                    self.health_care_expected_infections += self.last_infection_probability
                    if infection_status == True:
                        self.health_care_effective_contacts.append(1)
                        self.health_care_effective_contacts_infection_time.append(
                            np.where(effective_contacts_vector == 1)[0][0])
                        self.health_care_secondary_contact_ages.append(
                            secondary_contact_age)
                        if previously_infection_status == True:
                            self.previously_infected_list = self.previously_infected_list[1::]
                        else:
                            self.population_size -= 1
                    else:
                        self.health_care_effective_contacts.append(0)
                        self.health_care_effective_contacts_infection_time.append(
                            np.nan)
                        self.health_care_secondary_contact_ages.append(np.nan)
                else:
                    break

        # Municipality
        self.municipality_effective_contacts = []
        # Sum of the per-contact infection probabilities: the expected number of
        # infections in this layer, a low-variance version of the realised count (E38).
        self.municipality_expected_infections = 0.0
        # E95: the same sum over the ordinary (non-event) contacts only, and their count, so
        # the objective can put the expected event contacts and infections of B55 in place of
        # the sampled event rows.
        self.municipality_ordinary_expected_infections = 0.0
        self.municipality_ordinary_candidates = 0
        self.municipality_effective_contacts_infection_time = []
        self.municipality_secondary_contact_ages = []
        self.municipality_contact_ages = []
        # B54: event contacts carry the municipality rate times P[203] (locked at 1 for now).
        event_mask = getattr(self, 'municipality_event_mask', None)
        event_risk_ratio = (self.community_event['risk_ratio']
                            if self.community_event is not None else 1.0)
        if np.sum(self.municipality_contacts_matrix) > 0:
            for index, row in enumerate(self.municipality_contacts_matrix):
                if self.population_size > 0:
                    previously_infection_status = self.draw_from_previously_infected_set()
                    if previously_infection_status == True:
                        # Pop one from infected set
                        np.random.shuffle(self.previously_infected_list)
                        # pop one
                        case_id = int(self.previously_infected_list[0])
                        self.municipality_previously_infected_index_list = np.append(
                            self.municipality_previously_infected_index_list, case_id)
                        natural_immunity_status = self.natural_immunity_status_list[case_id-1]
                    else:
                        # Pop one from population set
                        self.municipality_previously_infected_index_list = np.append(
                            self.municipality_previously_infected_index_list, np.nan)
                        natural_immunity_status = False
                    vaccination_status = self.draw_vaccination_status()
                    secondary_contact_age = random.choices(
                        np.arange(100+1), weights=self.layer_age_p['municipality'])[0]
                    self.municipality_contact_ages.append(secondary_contact_age)
                    contact_attack_rate = municipality_attack_rate
                    if event_mask is not None and event_mask[index]:
                        contact_attack_rate = municipality_attack_rate * event_risk_ratio
                    infection_status, effective_contacts_vector = self.draw_infection_status(
                        contact_attack_rate, row, natural_immunity_status, vaccination_status,
                        secondary_contact_age, 'municipality')
                    self.municipality_expected_infections += self.last_infection_probability
                    if event_mask is None or not event_mask[index]:
                        self.municipality_ordinary_expected_infections += (
                            self.last_infection_probability)
                        self.municipality_ordinary_candidates += 1
                    if infection_status == True:
                        self.municipality_effective_contacts.append(1)
                        self.municipality_effective_contacts_infection_time.append(
                            np.where(effective_contacts_vector == 1)[0][0])
                        self.municipality_secondary_contact_ages.append(
                            secondary_contact_age)
                        if previously_infection_status == True:
                            self.previously_infected_list = self.previously_infected_list[1::]
                        else:
                            self.population_size -= 1
                    else:
                        self.municipality_effective_contacts.append(0)
                        self.municipality_effective_contacts_infection_time.append(
                            np.nan)
                        self.municipality_secondary_contact_ages.append(np.nan)
                else:
                    break

        return self.household_effective_contacts, self.population_size
