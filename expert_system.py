"""
expert_system.py
================
Rule-based Expert System core for football match & player performance analysis.

Components (classic expert-system architecture)
-----------------------------------------------
1. Working Memory       -> dict of facts (raw inputs, abstracted facts, inferred facts)
2. Knowledge Base       -> RULES: 10 production rules (IF-THEN)
3. Inference Engine     -> InferenceEngine.run(): forward chaining + conflict resolution
4. Explanation Facility -> FiredRule.evidence / InferenceResult.not_fired / .trace

Data-engineering helpers (CSV schema, validation, sample data, timeline analysis)
are also here. This module has NO Streamlit dependency, so it can be unit-tested
or run from the command line:  python expert_system.py
"""

from __future__ import annotations

import io
import operator
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# 0. DATA SCHEMA (single source of truth for sliders, CSV columns and validation)
# ---------------------------------------------------------------------------

POSITIONS = ["Center Back", "Defensive Mid", "Playmaker", "Winger", "Striker"]

# Numeric facts: label, valid range, default and step. Float defaults => float facts.
FACT_SPECS: dict[str, dict[str, Any]] = {
    "Player_Sprint_Fatigue": dict(label="Sprint fatigue (%)", min=0, max=100, default=60, step=1, scope="Player",
        desc="Estimated % loss of repeat-sprint capacity versus the player's own baseline (GPS / optical tracking)."),
    "Pass_Accuracy_Under_Press": dict(label="Pass accuracy under press (%)", min=0, max=100, default=78, step=1, scope="Player",
        desc="Share of the player's passes completed while under defensive pressure (last 15 minutes)."),
    "Distance_Covered_km": dict(label="Distance covered (km)", min=0.0, max=14.0, default=8.5, step=0.1, scope="Player",
        desc="Cumulative distance covered by the player so far in the match (never decreases over time)."),
    "Ball_Loss_Count": dict(label="Ball losses in danger zones (per 15')", min=0, max=15, default=3, step=1, scope="Player",
        desc="Possession losses by this player in dangerous zones during the last 15 minutes."),
    "Opponent_Build_Up_Time_s": dict(label="Opponent build-up time (s)", min=3.0, max=25.0, default=12.0, step=0.5, scope="Opponent",
        desc="Seconds the opponent needs to move the ball from winning it to our final third."),
    "Our_PPDA": dict(label="Our PPDA (lower = more pressing)", min=4.0, max=20.0, default=9.0, step=0.5, scope="Team",
        desc="Opponent passes allowed per our defensive action. Lower value = more intense pressing."),
    "Space_Between_Lines": dict(label="Space between lines (m)", min=5.0, max=30.0, default=11.0, step=0.5, scope="Team",
        desc="Distance in metres between our defensive line and our midfield line."),
    "Opponent_Through_Ball_Count": dict(label="Opponent through balls (per 15')", min=0, max=8, default=1, step=1, scope="Opponent",
        desc="Through balls attempted by the opponent in the last 15 minutes."),
    "Opponent_xG_Created": dict(label="Opponent xG created (last 15')", min=0.0, max=2.0, default=0.15, step=0.05, scope="Opponent",
        desc="Expected goals created by the opponent in the last 15 minutes."),
    "Midfield_Line_Height_m": dict(label="Midfield line height (m from own goal)", min=20.0, max=70.0, default=45.0, step=1.0, scope="Team",
        desc="Average distance in metres of our midfield line from our own goal."),
    "Substitutes_Available": dict(label="Substitutions available", min=0, max=5, default=3, step=1, scope="Team",
        desc="Substitutions the coach can still make."),
}

# CSV layout: "Minute" is the time index (needed for the timeline chart); the rest are facts.
FACT_COLUMNS = ["Player_Name", "Player_Position", *FACT_SPECS.keys()]
CSV_COLUMNS = ["Minute", *FACT_COLUMNS]

PLAYER_FIELDS = [k for k, v in FACT_SPECS.items() if v["scope"] == "Player"]     # one value per player
TEAM_FIELDS = [k for k, v in FACT_SPECS.items() if v["scope"] != "Player"]       # shared by the whole side
MAX_SQUAD = 30
MIN_DEF_LINE_M = 6.0        # a defensive line closer than this to our own goal is not a realistic shape

DEFAULT_FACTS: dict[str, Any] = {
    "Player_Name": "A. Moreno",
    "Player_Position": "Playmaker",
    **{k: v["default"] for k, v in FACT_SPECS.items()},
}


def cast_fact(name: str, value: Any) -> Any:
    """Coerce a value to the type the schema expects (int / float / str)."""
    spec = FACT_SPECS.get(name)
    if spec is None:
        return str(value)
    return float(value) if isinstance(spec["default"], float) else int(round(float(value)))


def row_to_facts(row: Any) -> dict[str, Any]:
    """Turn one CSV row (dict or Series) into a working-memory fact dictionary."""
    return {c: cast_fact(c, row[c]) for c in FACT_COLUMNS}


# ---------------------------------------------------------------------------
# 1. WORKING MEMORY HELPERS
# ---------------------------------------------------------------------------

OPERATORS = {
    ">": operator.gt, ">=": operator.ge, "<": operator.lt,
    "<=": operator.le, "==": operator.eq, "!=": operator.ne,
}

DX_PREFIX = "Diagnosis::"
SEVERITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Info": 3}


def dx(name: str) -> str:
    """Fact key asserted when a diagnosis is made. Diagnoses-as-facts enable rule chaining."""
    return f"{DX_PREFIX}{name}"


# Diagnosis names (constants avoid typos when rules refer to each other)
DX_PRESSING = "Ineffective Pressing Block"
DX_EXHAUSTION = "Player Exhaustion Risk"
DX_CENTRAL = "Defensive Vulnerability in Central Corridor"
DX_SUB_ALERT = "Substitution Alert"
DX_COLLAPSE = "Systemic Tactical Collapse Risk"
DX_PASSIVE = "Passive Deep Block"
DX_PRESS_RESIST = "Press-Resistance Failure"
DX_THREAT = "Imminent Goal Conceding Threat"
DX_INJURY = "High Soft-Tissue Injury Risk"
DX_DISJOINT = "Disjointed High Press (Exposed Backline)"
DX_NO_SUBS = "Exhaustion Without Substitutes"

# Thresholds used to turn raw tracking numbers into symbolic facts ("abstraction")
FAST_BUILDUP_MAX_SEC = 8.0
MEDIUM_BUILDUP_MAX_SEC = 15.0
HIGH_PRESS_MAX_PPDA = 8.0
MEDIUM_PRESS_MAX_PPDA = 12.0
HIGH_TURNOVERS_MIN = 8
MEDIUM_TURNOVERS_MIN = 4
FREQUENT_THROUGH_BALLS_MIN = 4
OCCASIONAL_THROUGH_BALLS_MIN = 2
LOW_MIDFIELD_LINE_M = 35.0
HIGH_MIDFIELD_LINE_M = 50.0
XG_DANGER = 0.75        # opponent xG per 15 min considered dangerous
XG_MEDIUM = 0.40

# Pass accuracy under press that counts as "poor" depends on the role: attackers receive with their back to goal
# and are marked tightly, so a defender and a striker must not share one threshold.
PRESS_RESISTANCE_CUTOFFS = {"Center Back": 70, "Defensive Mid": 70, "Playmaker": 70, "Winger": 62, "Striker": 55}
DEFAULT_PRESS_CUTOFF = 70

# Human-readable view of the abstraction thresholds above (shown in the UI and useful for the report).
THRESHOLD_TABLE: list[tuple[str, str, str]] = [
    ("Opponent_Build_Up_Speed", "Fast",       f"build-up time <= {FAST_BUILDUP_MAX_SEC:g} s"),
    ("Opponent_Build_Up_Speed", "Medium",     f"{FAST_BUILDUP_MAX_SEC:g} s < time <= {MEDIUM_BUILDUP_MAX_SEC:g} s"),
    ("Opponent_Build_Up_Speed", "Slow",       f"time > {MEDIUM_BUILDUP_MAX_SEC:g} s"),
    ("Our_Pressing_Intensity",  "High",       f"PPDA <= {HIGH_PRESS_MAX_PPDA:g}"),
    ("Our_Pressing_Intensity",  "Medium",     f"{HIGH_PRESS_MAX_PPDA:g} < PPDA <= {MEDIUM_PRESS_MAX_PPDA:g}"),
    ("Our_Pressing_Intensity",  "Low",        f"PPDA > {MEDIUM_PRESS_MAX_PPDA:g}"),
    ("Ball_Loss_Turnovers",     "High",       f"losses >= {HIGH_TURNOVERS_MIN} per 15'"),
    ("Ball_Loss_Turnovers",     "Medium",     f"{MEDIUM_TURNOVERS_MIN} <= losses < {HIGH_TURNOVERS_MIN}"),
    ("Ball_Loss_Turnovers",     "Low",        f"losses < {MEDIUM_TURNOVERS_MIN}"),
    ("Press_Resistance_Level",  "Poor",       "pass accuracy under press < " + " / ".join(
        f"{v} % ({k})" for k, v in {"Center Back / Defensive Mid / Playmaker": 70, "Winger": 62, "Striker": 55}.items())),
    ("Press_Resistance_Level",  "OK",         "pass accuracy at or above the benchmark for the player's position"),
    ("Opponent_Through_Balls",  "Frequent",   f"through balls >= {FREQUENT_THROUGH_BALLS_MIN} per 15'"),
    ("Opponent_Through_Balls",  "Occasional", f"{OCCASIONAL_THROUGH_BALLS_MIN} <= count < {FREQUENT_THROUGH_BALLS_MIN}"),
    ("Opponent_Through_Balls",  "Rare",       f"count < {OCCASIONAL_THROUGH_BALLS_MIN}"),
    ("Midfield_Line_Height",    "Low",        f"height < {LOW_MIDFIELD_LINE_M:g} m"),
    ("Midfield_Line_Height",    "Medium",     f"{LOW_MIDFIELD_LINE_M:g} m <= height <= {HIGH_MIDFIELD_LINE_M:g} m"),
    ("Midfield_Line_Height",    "High",       f"height > {HIGH_MIDFIELD_LINE_M:g} m"),
    ("Opponent_Threat_Level",   "High",       f"opponent xG > {XG_DANGER:g} per 15'"),
    ("Opponent_Threat_Level",   "Medium",     f"{XG_MEDIUM:g} < xG <= {XG_DANGER:g}"),
    ("Opponent_Threat_Level",   "Low",        f"xG <= {XG_MEDIUM:g}"),
]


def _fmt(value: Any) -> str:
    return f'"{value}"' if isinstance(value, str) else str(value)


# ---------------------------------------------------------------------------
# 2. KNOWLEDGE BASE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Condition:
    """A single IF-clause: <fact> <operator> <value>."""
    fact: str
    op: str
    value: Any

    def evaluate(self, wm: dict[str, Any]) -> tuple[bool, Any]:
        if self.fact not in wm:
            return False, None
        actual = wm[self.fact]
        return bool(OPERATORS[self.op](actual, self.value)), actual

    def describe(self) -> str:
        if self.fact.startswith(DX_PREFIX):
            return f'Diagnosis "{self.fact[len(DX_PREFIX):]}" has been made'
        return f"{self.fact} {self.op} {_fmt(self.value)}"


@dataclass
class Rule:
    """Production rule: IF (all conditions) THEN (diagnosis + recommendation)."""
    rule_id: str
    name: str
    conditions: list[Condition]
    diagnosis: str
    recommendation: str          # may contain {Fact_Name} placeholders
    severity: str                # "Critical" | "High" | "Medium" | "Info"
    rationale: str               # football reasoning behind the rule
    priority: int = 0            # conflict resolution: higher fires first
    source: str = "Core"         # "Core" or "Extended"
    supersedes: tuple[str, ...] = ()   # IDs of rules whose advice this rule merges into one broader recommendation
    scope: str = "Team"          # "Player": about one player (squad view) | "Team": about the whole side

    def matches(self, wm: dict[str, Any]) -> bool:
        return all(c.evaluate(wm)[0] for c in self.conditions)

    def as_text(self) -> str:
        ifs = " AND ".join(c.describe() for c in self.conditions)
        return f'IF {ifs} THEN Diagnosis = "{self.diagnosis}" AND Recommendation = "{self.recommendation}"'


RULES: list[Rule] = [
    # ---- CORE RULES (R1-R3) -----------------------------------------------
    Rule(
        "R1", "Ineffective pressing vs fast build-up",
        [Condition("Opponent_Build_Up_Speed", "==", "Fast"), Condition("Our_Pressing_Intensity", "==", "Low")],
        DX_PRESSING, "Push defensive line higher and press holding midfielder.", "High",
        "A fast-building opponent is only stoppable if the first phase is disrupted. With low pressing "
        "intensity the opponent circulates the ball unchallenged and reaches the final third quickly. "
        "Pushing the line up and pressing the holding midfielder cuts the link between defence and attack.",
        priority=30,
    ),
    Rule(
        "R2", "Sprint fatigue + turnovers = exhaustion",
        [Condition("Player_Sprint_Fatigue", ">", 85), Condition("Ball_Loss_Turnovers", "==", "High")],
        DX_EXHAUSTION, "Immediate substitution required ({Player_Name}).", "Critical",
        "Sprint fatigue above 85 % means repeat-sprint capacity is nearly depleted. Combined with many ball "
        "losses, the drop in decision-making and technique is a signature of physical exhaustion.",
        priority=40, scope="Player",
    ),
    Rule(
        "R3", "Open central corridor",
        [Condition("Space_Between_Lines", ">", 15), Condition("Opponent_Through_Balls", "==", "Frequent")],
        DX_CENTRAL, "Compact the block by dropping the defensive midfielder deeper.", "High",
        "More than 15 m between defensive and midfield lines gives opposition playmakers room to receive "
        "between the lines. Frequent through balls show they are exploiting it. A deeper defensive "
        "midfielder shrinks the gap and shields the central corridor.",
        priority=30, supersedes=("R6",),
    ),
    # ---- EXTENDED RULES (R4-R6) ---------------------------------------------
    Rule(
        "R4", "Actionable substitution alert (chained from R2)",
        [Condition(dx(DX_EXHAUSTION), "==", True), Condition("Substitutes_Available", ">", 0)],
        DX_SUB_ALERT,
        "Prepare the replacement for {Player_Name} now; {Substitutes_Available} substitution(s) still available.",
        "Critical",
        "An exhaustion diagnosis only becomes actionable if the bench has substitutions left. "
        "This rule chains on the conclusion of R2.",
        priority=35, source="Extended", supersedes=("R2",), scope="Player",
    ),
    Rule(
        "R5", "Two defensive problems at once (chained from R1 + R3)",
        [Condition(dx(DX_PRESSING), "==", True), Condition(dx(DX_CENTRAL), "==", True)],
        DX_COLLAPSE,
        "Change shape (e.g. compact 4-5-1 mid-block) and relay new instructions at the next stoppage "
        "instead of making isolated fixes.",
        "Critical",
        "A broken press (R1) plus an open central corridor (R3) means the team is stretched vertically and "
        "cannot recover. Two separate adjustments would conflict, so a structural change is advised.",
        priority=50, source="Extended", supersedes=("R1", "R3", "R6"),
    ),
    Rule(
        "R6", "Passive deep block",
        [Condition("Midfield_Line_Height", "==", "Low"), Condition("Our_Pressing_Intensity", "==", "Low")],
        DX_PASSIVE, "Raise the midfield line by 8-10 m and trigger the press on backward passes.", "Medium",
        "A low midfield line plus low pressing invites sustained opponent possession near our box and "
        "gives away territory.",
        priority=10, source="Extended",
    ),
    # ---- NEW RULES (R7-R10) -------------------------------------------------
    Rule(
        "R7", "Press-resistance failure",
        [Condition("Press_Resistance_Level", "==", "Poor"), Condition("Ball_Loss_Turnovers", "==", "High")],
        DX_PRESS_RESIST,
        "Drop a deep-lying playmaker into the first line to create a passing triangle and give "
        "{Player_Name} a safe outlet.",
        "High",
        "Passing accuracy below the benchmark for the player's role (70 % for defenders and midfielders, 62 % for "
        "wingers, 55 % for strikers) plus a high number of dangerous-zone losses shows the team cannot play out of "
        "the press. A deep-lying playmaker adds a third passing angle.",
        priority=25, source="Extended", scope="Player",
    ),
    Rule(
        "R8", "Imminent goal threat (chained from R3)",
        [Condition("Opponent_xG_Created", ">", XG_DANGER), Condition(dx(DX_CENTRAL), "==", True)],
        DX_THREAT,
        "Give an immediate tactical-foul instruction to break up transitions and switch to a double pivot.",
        "Critical",
        "Opponent xG above 0.75 in 15 minutes means high-quality chances are already being created. Combined "
        "with the open central corridor (R3) the next goal is likely. Fouling stops the transition; a double "
        "pivot closes the corridor.",
        priority=60, source="Extended", supersedes=("R6",),
    ),
    Rule(
        "R9", "Workload overload / soft-tissue risk",
        [Condition("Distance_Covered_km", ">", 11.5), Condition("Player_Sprint_Fatigue", ">", 80)],
        DX_INJURY,
        "Apply workload management: reduce {Player_Name}'s high-intensity running or sub off this key "
        "starter ({Player_Position}).",
        "High",
        "Covering more than 11.5 km at over 80 % sprint fatigue is the profile where hamstring and "
        "calf strains rise sharply, because neuromuscular control degrades with fatigue.",
        priority=38, source="Extended", scope="Player",
    ),
    Rule(
        "R10", "Disjointed high press",
        [Condition("Our_Pressing_Intensity", "==", "High"), Condition("Space_Between_Lines", ">", 16)],
        DX_DISJOINT,
        "Either step the defensive line up by 7 m to close the gap, or drop into a mid-block "
        "to restore compactness.",
        "High",
        "Pressing high while the lines are more than 16 m apart means the front players press but the "
        "backline does not follow, leaving space behind the midfield for a single pass to exploit.",
        priority=28, source="Extended",
    ),
    Rule(
        "R11", "Exhausted player, no substitutions left (chained from R2)",
        [Condition(dx(DX_EXHAUSTION), "==", True), Condition("Substitutes_Available", "==", 0)],
        DX_NO_SUBS,
        "No substitutions left: protect {Player_Name} by cutting his running load (move him to a less demanding "
        "role or position and reduce his pressing duties).",
        "Critical",
        "R2 asks for an immediate substitution, which is impossible without substitutions. The only remaining "
        "lever is to reduce the player's workload inside the current shape.",
        priority=34, source="Extended", supersedes=("R2",), scope="Player",
    ),
]


# ---------------------------------------------------------------------------
# 3. INFERENCE ENGINE (forward chaining)
# ---------------------------------------------------------------------------

@dataclass
class FiredRule:
    """Record of one rule firing, kept for the Explanation Facility."""
    rule: Rule
    cycle: int
    evidence: list[tuple[Condition, Any]]
    recommendation: str
    superseded_by: str | None = None        # set when a broader rule covers this rule's advice


@dataclass
class InferenceResult:
    working_memory: dict[str, Any]
    origin: dict[str, str]
    fired: list[FiredRule]
    not_fired: list[tuple[Rule, list[str]]]
    trace: list[str] = field(default_factory=list)

    @property
    def active(self) -> list[FiredRule]:
        """Fired rules whose advice is NOT already covered by a broader rule."""
        return [f for f in self.fired if f.superseded_by is None]


class InferenceEngine:
    """
    Forward-chaining (data-driven) inference engine.

    1. ABSTRACT numeric measurements into symbolic facts (e.g. PPDA 14 -> "Low").
    2. Repeat: MATCH applicable rules -> RESOLVE conflicts (highest priority, then KB order)
       -> FIRE one rule (assert its diagnosis as a fact, possibly enabling other rules)
       until the agenda is empty. Each rule fires at most once (refraction).
    """

    def __init__(self, rules: list[Rule]):
        self.rules = rules

    @staticmethod
    def _abstract(wm: dict, origin: dict, trace: list[str]) -> None:
        def put(name: str, value: Any, why: str) -> None:
            wm[name] = value
            origin[name] = "Abstracted"
            trace.append(f"[ABSTRACT] {name} = {_fmt(value)}   ({why})")

        t = wm["Opponent_Build_Up_Time_s"]
        put("Opponent_Build_Up_Speed",
            "Fast" if t <= FAST_BUILDUP_MAX_SEC else "Medium" if t <= MEDIUM_BUILDUP_MAX_SEC else "Slow",
            f"{t:.1f} s to reach final third")
        p = wm["Our_PPDA"]
        put("Our_Pressing_Intensity",
            "High" if p <= HIGH_PRESS_MAX_PPDA else "Medium" if p <= MEDIUM_PRESS_MAX_PPDA else "Low",
            f"PPDA {p:.1f}; lower PPDA = more intense")
        n = wm["Ball_Loss_Count"]
        put("Ball_Loss_Turnovers",
            "High" if n >= HIGH_TURNOVERS_MIN else "Medium" if n >= MEDIUM_TURNOVERS_MIN else "Low",
            f"{n} dangerous-zone losses / 15 min")
        tb = wm["Opponent_Through_Ball_Count"]
        put("Opponent_Through_Balls",
            "Frequent" if tb >= FREQUENT_THROUGH_BALLS_MIN else "Occasional" if tb >= OCCASIONAL_THROUGH_BALLS_MIN else "Rare",
            f"{tb} through balls / 15 min")
        h = wm["Midfield_Line_Height_m"]
        put("Midfield_Line_Height",
            "Low" if h < LOW_MIDFIELD_LINE_M else "High" if h > HIGH_MIDFIELD_LINE_M else "Medium",
            f"{h:.0f} m from own goal")
        x = wm["Opponent_xG_Created"]
        put("Opponent_Threat_Level",
            "High" if x > XG_DANGER else "Medium" if x > XG_MEDIUM else "Low",
            f"opponent xG {x:.2f} in last 15 min")
        pos, pa = wm["Player_Position"], wm["Pass_Accuracy_Under_Press"]
        bench = PRESS_RESISTANCE_CUTOFFS.get(pos, DEFAULT_PRESS_CUTOFF)
        wm["Press_Resistance_Benchmark"] = bench
        origin["Press_Resistance_Benchmark"] = "Abstracted"
        put("Press_Resistance_Level", "Poor" if pa < bench else "OK", f"pass accuracy {pa}% vs {bench}% benchmark for a {pos}")

    def run(self, raw_facts: dict[str, Any]) -> InferenceResult:
        wm = dict(raw_facts)
        origin = {k: "Input" for k in wm}
        trace: list[str] = []
        fired: list[FiredRule] = []
        fired_ids: set[str] = set()

        self._abstract(wm, origin, trace)

        cycle = 0
        while True:
            cycle += 1
            agenda = [r for r in self.rules if r.rule_id not in fired_ids and r.matches(wm)]
            if not agenda:
                trace.append(f"[CYCLE {cycle}] Agenda empty -> no more rules applicable. Inference complete.")
                break
            agenda.sort(key=lambda r: -r.priority)   # stable: ties keep KB order
            rule = agenda[0]
            trace.append(f"[CYCLE {cycle}] Agenda: {[r.rule_id for r in agenda]} "
                         f"-> selected {rule.rule_id} (highest priority {rule.priority})")

            evidence = [(c, c.evaluate(wm)[1]) for c in rule.conditions]
            wm[dx(rule.diagnosis)] = True
            origin[dx(rule.diagnosis)] = f"Inferred by {rule.rule_id}"
            fired.append(FiredRule(rule, cycle, evidence, rule.recommendation.format_map(wm)))
            fired_ids.add(rule.rule_id)
            trace.append(f'[FIRE] {rule.rule_id} "{rule.name}" -> asserted fact {dx(rule.diagnosis)} = True')

        # Conflict resolution (post-inference): a rule that supersedes others takes precedence over them, either
        # because its advice already includes theirs (R5 over R1/R3) or because it contradicts it (R8 over R6).
        # Superseded diagnoses stay in working memory (chained rules still work) but are shown as "superseded by Rx".
        by_id = {f.rule.rule_id: f for f in fired}
        for f in sorted(fired, key=lambda f: -f.rule.priority):          # the highest-priority rule wins
            for sid in f.rule.supersedes:
                target = by_id.get(sid)
                if target is not None and target.superseded_by is None:
                    target.superseded_by = f.rule.rule_id
                    trace.append(f"[RESOLVE] {sid} is superseded by {f.rule.rule_id} "
                                 f"(its advice is included in, or conflicts with, the higher-priority rule)")

        not_fired: list[tuple[Rule, list[str]]] = []
        for r in self.rules:
            if r.rule_id in fired_ids:
                continue
            reasons = []
            for c in r.conditions:
                ok, actual = c.evaluate(wm)
                if not ok:
                    shown = "not established" if actual is None else _fmt(actual)
                    reasons.append(f"{c.describe()}  (actual: {shown})")
            not_fired.append((r, reasons))
        return InferenceResult(wm, origin, fired, not_fired, trace)


# ---------------------------------------------------------------------------
# 4. DATA ENGINEERING: sample data, CSV validation, timeline analysis
# ---------------------------------------------------------------------------

STORY_PLAYER = "A. Moreno"      # the player whose 90 minutes drive the demo story (and the tests)

# Team / opponent facts are shared by every player in the same window:
# (minute, opp build-up s, PPDA, space between lines, through balls, opp xG, midfield line m, subs left)
_TEAM_WINDOWS = [
    (15, 14.0,  7.5, 11.0, 0, 0.05, 55.0, 5),
    (30, 13.0,  7.0, 13.0, 1, 0.12, 53.0, 5),
    (45, 11.0,  7.8, 16.5, 2, 0.20, 51.0, 5),   # R10: press high, lines split
    (60,  7.5, 12.5, 15.5, 3, 0.38, 44.0, 4),   # R1: fast build-up vs weak press
    (75,  7.0, 14.0, 17.0, 5, 0.82, 34.0, 3),   # R1, R3, R5, R6, R7, R8
    (90,  6.5, 15.0, 18.5, 6, 1.10, 31.0, 2),   # almost every rule
]

# Player-specific series per 15-minute window: fatigue %, pass accuracy under press %, distance km, ball losses
_SQUAD = {
    "A. Moreno":  ("Defensive Mid", [22, 38, 52, 68, 84, 92], [84, 80, 76, 71, 64, 58],
                   [1.9, 3.8, 5.7, 7.7, 9.8, 11.9], [2, 3, 4, 6, 9, 11]),
    "L. Haas":    ("Center Back",   [18, 30, 41, 55, 68, 79], [88, 86, 83, 80, 76, 72],
                   [1.6, 3.3, 5.0, 6.7, 8.5, 10.2], [1, 1, 2, 3, 4, 5]),
    "K. Daniels": ("Playmaker",     [25, 41, 57, 73, 87, 95], [82, 78, 74, 68, 60, 52],
                   [2.0, 4.1, 6.2, 8.4, 10.6, 12.3], [2, 3, 5, 7, 10, 12]),
    "R. Kovac":   ("Winger",        [28, 44, 58, 69, 78, 84], [79, 77, 75, 73, 71, 69],
                   [2.1, 4.3, 6.5, 8.7, 10.8, 12.0], [2, 3, 4, 5, 6, 7]),
    "T. Brandt":  ("Striker",       [20, 35, 47, 60, 72, 81], [70, 68, 66, 65, 64, 63],
                   [2.0, 4.0, 5.9, 7.8, 9.6, 11.2], [3, 5, 6, 8, 9, 9]),
}


def sample_dataframe() -> pd.DataFrame:
    """A 90-minute demo match: 5 players x six 15-minute windows (rows ordered by minute, then player)."""
    rows = []
    for i, (minute, build, ppda, space, tb, xg, mid, subs) in enumerate(_TEAM_WINDOWS):
        for name, (pos, fat, pas, dist, loss) in _SQUAD.items():
            rows.append({
                "Minute": minute, "Player_Name": name, "Player_Position": pos,
                "Player_Sprint_Fatigue": fat[i], "Pass_Accuracy_Under_Press": pas[i],
                "Distance_Covered_km": dist[i], "Ball_Loss_Count": loss[i],
                "Opponent_Build_Up_Time_s": build, "Our_PPDA": ppda, "Space_Between_Lines": space,
                "Opponent_Through_Ball_Count": tb, "Opponent_xG_Created": xg,
                "Midfield_Line_Height_m": mid, "Substitutes_Available": subs,
            })
    return pd.DataFrame(rows)[CSV_COLUMNS]


def sample_csv_bytes() -> bytes:
    return sample_dataframe().to_csv(index=False).encode("utf-8")


def validate_dataframe(raw: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    """Validate and clean an uploaded CSV. Returns (clean_df | None, errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in FACT_COLUMNS if c not in df.columns]
    if missing:
        return None, [f"Missing required column(s): {', '.join(missing)}"], warnings

    if "Minute" not in df.columns:
        per_player = df["Player_Name"].astype(str)
        df.insert(0, "Minute", (15 * (df.groupby(per_player).cumcount() + 1)).to_numpy())
        warnings.append("No 'Minute' column found: assumed 15-minute intervals per player.")

    numeric_cols = ["Minute", *FACT_SPECS.keys()]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad_rows = df[numeric_cols].isna().any(axis=1)
    if bad_rows.any():
        warnings.append(f"Dropped {int(bad_rows.sum())} row(s) with missing or non-numeric values.")
        df = df[~bad_rows]
    if df.empty:
        return None, ["The file contains no valid rows."], warnings

    for col, spec in FACT_SPECS.items():
        outside = int(((df[col] < spec["min"]) | (df[col] > spec["max"])).sum())
        if outside:
            warnings.append(f"{outside} value(s) in '{col}' were outside [{spec['min']}, {spec['max']}] and were clipped.")
            df[col] = df[col].clip(spec["min"], spec["max"])

    df["Player_Name"] = df["Player_Name"].astype(str).str.strip()
    df["Player_Position"] = df["Player_Position"].astype(str).str.strip()
    bad_pos = ~df["Player_Position"].isin(POSITIONS)
    if bad_pos.any():
        warnings.append(f"{int(bad_pos.sum())} unknown position(s) replaced by 'Playmaker'. Valid: {', '.join(POSITIONS)}.")
        df.loc[bad_pos, "Player_Position"] = "Playmaker"

    # ---- plausibility / consistency checks: reported as warnings, the data itself is kept ----------------------
    dup = df.duplicated(subset=["Player_Name", "Minute"], keep="last")
    if dup.any():
        warnings.append(f"{int(dup.sum())} duplicate row(s) for the same player and minute: only the last one was kept.")
        df = df[~dup]
    if ((df["Minute"] < 1) | (df["Minute"] > 130)).any():
        warnings.append("Some 'Minute' values are outside 1-130.")
    ordered = df.sort_values(["Player_Name", "Minute"], kind="stable")
    decreasing = [n for n, g in ordered.groupby("Player_Name") if (g["Distance_Covered_km"].diff().dropna() < -1e-9).any()]
    if decreasing:
        warnings.append("Distance_Covered_km goes DOWN over time for: " + ", ".join(decreasing[:5])
                        + (" ..." if len(decreasing) > 5 else "") + ". It is a cumulative metric and can only grow.")
    too_far = df["Distance_Covered_km"] > 0.2 * df["Minute"] + 0.5
    if too_far.any():
        warnings.append(f"{int(too_far.sum())} row(s) show an implausible distance for the minute (more than 0.2 km per minute).")
    if (df.groupby("Minute")["Substitutes_Available"].max().diff().dropna() > 0).any():
        warnings.append("Substitutes_Available goes UP during the match; it can only go down.")
    mixed = [c for c in TEAM_FIELDS if (df.groupby("Minute")[c].nunique() > 1).any()]
    if mixed:
        warnings.append("Team/opponent columns differ between players in the same minute (" + ", ".join(mixed)
                        + "). Each player is analysed with his own row, so team alerts may disagree.")

    return df[CSV_COLUMNS].sort_values("Minute", kind="stable").reset_index(drop=True), errors, warnings


def build_squad_frame(players: pd.DataFrame, team: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """
    Turn the editable squad table (one row per player) plus the shared team/opponent values into a clean
    frame with one working-memory row per player. Blank names, duplicate names, unknown positions and
    empty or out-of-range numbers are repaired and reported instead of crashing the analysis.
    """
    warnings: list[str] = []
    records = players.to_dict("records")
    if len(records) > MAX_SQUAD:
        warnings.append(f"Only the first {MAX_SQUAD} players are analysed.")
        records = records[:MAX_SQUAD]
    rows, used = [], {}
    unnamed = dupes = bad_pos = filled = clipped = 0
    for i, rec in enumerate(records, start=1):
        raw = rec.get("Player_Name")
        name = "" if raw is None or (not isinstance(raw, str) and pd.isna(raw)) else str(raw).strip()
        if not name:
            name, unnamed = f"Player {i}", unnamed + 1
        used[name] = used.get(name, 0) + 1
        if used[name] > 1:
            name, dupes = f"{name} ({used[name]})", dupes + 1
        pos = rec.get("Player_Position")
        if pos not in POSITIONS:
            pos, bad_pos = "Playmaker", bad_pos + 1
        row = {"Player_Name": name, "Player_Position": pos}
        for col in PLAYER_FIELDS:
            spec = FACT_SPECS[col]
            try:
                v = float(rec.get(col))
            except (TypeError, ValueError):
                v = float("nan")
            if pd.isna(v):
                v, filled = spec["default"], filled + 1
            elif v < spec["min"] or v > spec["max"]:
                v, clipped = min(max(v, spec["min"]), spec["max"]), clipped + 1
            row[col] = cast_fact(col, v)
        for col in TEAM_FIELDS:
            row[col] = cast_fact(col, team[col])
        rows.append(row)
    for count, text in ((unnamed, "unnamed player(s) were called 'Player N'"), (dupes, "duplicate name(s) were renamed"),
                        (bad_pos, "unknown position(s) were replaced by 'Playmaker'"),
                        (filled, "empty value(s) were filled with defaults"), (clipped, "value(s) were clipped to the valid range")):
        if count:
            warnings.append(f"{count} {text}.")
    return pd.DataFrame(rows, columns=FACT_COLUMNS), warnings


def check_consistency(facts: dict[str, Any]) -> list[str]:
    """Physical-plausibility problems in one set of facts (the dashboard shows them as a data check)."""
    issues = []
    mid, gap = float(facts["Midfield_Line_Height_m"]), float(facts["Space_Between_Lines"])
    if mid - gap < MIN_DEF_LINE_M:
        issues.append(f"A {mid:.0f} m midfield line with a {gap:.1f} m gap puts the defensive line at {mid - gap:.0f} m, "
                      f"on or behind our own goal line. Check 'Midfield line height' and 'Space between lines'.")
    return issues


def substitution_capacity(results: list[InferenceResult]) -> tuple[int, int]:
    """(players showing exhaustion, substitutions the coach still has)."""
    if not results:
        return 0, 0
    exhausted = sum(1 for r in results if any(f.rule.rule_id == "R2" for f in r.fired))
    return exhausted, int(results[0].working_memory["Substitutes_Available"])


def analyze_timeline(df: pd.DataFrame, engine: InferenceEngine) -> list[InferenceResult]:
    """Run the expert system on every row (time window) of a validated DataFrame."""
    return [engine.run(row_to_facts(r)) for r in df.to_dict("records")]


def squad_snapshot(df_at_minute: pd.DataFrame, engine: InferenceEngine
                   ) -> tuple[pd.DataFrame, list[InferenceResult], list[FiredRule]]:
    """
    Analyse every player present in one time window.

    Returns (table, results, team_alerts):
      table       - one row per player, ranked by player-level risk (worst severity, then fatigue)
      results     - InferenceResult per input row (same order as df_at_minute)
      team_alerts - active Team-scope alerts (they apply to everyone, so they are listed once)
    """
    recs = df_at_minute.to_dict("records")
    results = [engine.run(row_to_facts(r)) for r in recs]
    rows, team = [], {}
    for rec, res in zip(recs, results):
        mine = sorted((f for f in res.active if f.rule.scope == "Player"),
                      key=lambda f: (SEVERITY_ORDER[f.rule.severity], f.cycle))
        for f in res.active:
            if f.rule.scope == "Team":
                team.setdefault(f.rule.rule_id, f)
        rows.append({
            "Player": rec["Player_Name"], "Position": rec["Player_Position"],
            "Status": mine[0].rule.severity if mine else "OK",
            "Fatigue %": cast_fact("Player_Sprint_Fatigue", rec["Player_Sprint_Fatigue"]),
            "Pass acc. %": cast_fact("Pass_Accuracy_Under_Press", rec["Pass_Accuracy_Under_Press"]),
            "Distance km": cast_fact("Distance_Covered_km", rec["Distance_Covered_km"]),
            "Ball losses": cast_fact("Ball_Loss_Count", rec["Ball_Loss_Count"]),
            "Player alerts": " · ".join(f.rule.diagnosis for f in mine) or "—",
            "Recommendation": mine[0].recommendation if mine else "No player-level alert",
        })
    order = sorted(range(len(rows)), key=lambda i: (SEVERITY_ORDER.get(rows[i]["Status"], 9), -rows[i]["Fatigue %"]))
    table = pd.DataFrame(rows).iloc[order].reset_index(drop=True) if rows else pd.DataFrame(rows)
    if rows:
        table.insert(0, "Rank", range(1, len(table) + 1))
    team_alerts = sorted(team.values(), key=lambda f: (SEVERITY_ORDER[f.rule.severity], f.cycle))
    return table, results, team_alerts


# ---------------------------------------------------------------------------
# Command-line demo:  python expert_system.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    engine = InferenceEngine(RULES)
    frame = sample_dataframe()
    for (_, row), res in zip(frame.iterrows(), analyze_timeline(frame, engine)):
        print(f"Minute {int(row['Minute']):>2}: {[f.rule.rule_id for f in res.fired] or 'no alerts'}")
