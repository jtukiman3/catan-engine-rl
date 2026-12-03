"""Treatment points and the one rule: a covariate may adjust an estimate only if the treatment cannot
have affected it.

| point     | arms first differ at          | legal covariates                                    |
|-----------|-------------------------------|-----------------------------------------------------|
| board     | the map (e.g. a generator)    | seat                                                |
| setup     | initial placement             | seat, board                                         |
| play      | the first main-phase decision | seat, board, post_setup (state at round 0)          |
| turn:N    | round N                       | seat, board, post_setup, round:M for 1 <= M <= N    |

``turn:0`` is ``play``. Dice luck is not offered: in this engine the dice share one random stream
with steals and other draws, so after the first steal the dice a seat sees depend on the policies,
and the luck-eval accounting (``luck.py``, branch luck-eval) measures production, which depends on
placement. Asking for ``dice`` is refused with that reason.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

POINTS = ("board", "setup", "play")


class LeakageError(ValueError):
    """A covariate measured at or after the treatment point was asked for."""


@dataclass(frozen=True)
class Point:
    kind: str            # board | setup | play | turn
    round: int | None    # N for turn:N; 0 for play; None before play

    def __str__(self) -> str:
        return f"turn:{self.round}" if self.kind == "turn" else self.kind

    @property
    def rank(self) -> tuple[int, int]:
        return {"board": (0, 0), "setup": (1, 0), "play": (2, 0)}.get(self.kind, (2, self.round or 0))


def parse_point(text: str) -> Point:
    text = str(text).strip().lower()
    if text in POINTS:
        return Point(text, 0 if text == "play" else None)
    match = re.fullmatch(r"turn:(\d+)", text)
    if match:
        n = int(match.group(1))
        return Point("play", 0) if n == 0 else Point("turn", n)
    raise ValueError(f"unknown treatment point {text!r}: use board, setup, play or turn:N (N >= 0)")


def state_round(name: str) -> int | None:
    """The round of a state covariate (post_setup = 0, round:M = M), None for seat/board."""
    if name == "post_setup":
        return 0
    match = re.fullmatch(r"round:(\d+)", name)
    return int(match.group(1)) if match else None


def legal(point: Point) -> list[str]:
    out = ["seat"]
    if point.kind != "board":
        out.append("board")
    if point.kind in ("play", "turn"):
        out.append("post_setup")
    if point.kind == "turn":
        out.append(f"round:{point.round}")
    return out


def _why(point: Point, name: str) -> str:
    if name == "dice":
        return ("dice luck is not exogenous in this engine: the dice share one random stream with steals and "
                "card draws, so the rolls a game sees depend on the policies after the first steal, and the "
                "luck-eval terms measure production, which depends on placement")
    r = state_round(name)
    if name == "board" and point.kind == "board":
        return "the arms differ in the map itself, so board features are part of the treatment"
    if r is not None:
        when = "the post-setup state (round 0)" if r == 0 else f"the state at round {r}"
        if point.kind in ("board", "setup"):
            return (f"{when} is measured after the treatment point {point}: the arms' "
                    f"{'maps' if point.kind == 'board' else 'initial placements'} differ, so it already "
                    "contains the treatment's effect and adjusting for it would absorb (bias) the effect")
        return (f"{when} is measured after the treatment point {point} (the arms differ from round "
                f"{point.round or 0} on), so it already contains part of the treatment's effect")
    return f"unknown covariate {name!r} (known: seat, board, post_setup, round:N)"


def resolve(point: Point, covariates: str | list[str] | None) -> list[str]:
    """The covariates to use: ``auto`` (every legal one), ``none``, or an explicit list (checked)."""
    if covariates in (None, "auto"):
        return legal(point)
    if covariates == "none" or covariates == []:
        return []
    names = [c.strip() for c in (covariates.split(",") if isinstance(covariates, str) else covariates) if c.strip()]
    allowed = set(legal(point))
    if point.kind == "turn":
        allowed |= {f"round:{m}" for m in range(1, point.round + 1)}
    bad = [n for n in names if n not in allowed]
    if bad:
        reasons = "; ".join(f"{n}: {_why(point, n)}" for n in bad)
        raise LeakageError(f"refused covariate(s) {', '.join(bad)} at treatment point {point} -- {reasons}. "
                           f"Allowed at {point}: {', '.join(legal(point))}"
                           + (" (and round:M for M <= N)" if point.kind == "turn" else "") + ".")
    return list(dict.fromkeys(names))


def rounds_needed(covariates: list[str]) -> list[int]:
    return sorted({r for r in (state_round(c) for c in covariates) if r is not None})


def points_up_to(point: Point) -> list[Point]:
    """The declared point and every earlier standard point (for per-point variance-reduction tables)."""
    out = [Point("board", None), Point("setup", None), Point("play", 0)]
    out = [p for p in out if p.rank <= point.rank]
    if point.kind == "turn":
        out.append(point)
    return out
