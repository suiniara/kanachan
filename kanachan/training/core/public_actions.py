"""Bridge RoundProgress public tokens and the annotation action vocabulary."""

from collections.abc import Sequence

from torch import Tensor

from kanachan.structured_v2 import CHI_TABLE, PON_TABLE

# src/annotation/annotation.hpp. 543..545 are the three relative ron sources.
SKIP = 221
CHI = 222
PON = 312
DAIMINKAN = 432
RON = 543


def decode_public_action(token: int) -> tuple[str, int, int]:
    """Return kind, absolute actor and exact action ID, retaining red fives and flags."""
    for offset, width, base, kind in (
        (5, 148, 0, "dahai"),
        (597, 90, CHI, "chi"),
        (957, 120, PON, "pon"),
        (1437, 111, DAIMINKAN, "dmk"),
        (1881, 34, 148, "ankan"),
        (2017, 37, 182, "kakan"),
    ):
        if offset <= token < offset + 4 * width:
            actor, code = divmod(token - offset, width)
            return kind, actor, base + code
    raise ValueError(f"Unsupported or invalid progression token: {token}.")


def check_call_source(previous: int, actor: int, action: int) -> None:
    """Check the called tile and relative source against the preceding discard."""
    if CHI <= action < PON:
        source, tile = (actor - 1) % 4, CHI_TABLE[action - CHI][2]
    elif PON <= action < DAIMINKAN:
        rel, code = divmod(action - PON, 40)
        source, tile = (actor + 1 + rel) % 4, PON_TABLE[code][2]
    elif DAIMINKAN <= action < RON:
        rel, tile = divmod(action - DAIMINKAN, 37)
        source = (actor + 1 + rel) % 4
    else:
        return
    if not 5 <= previous < 597 or (previous - 5) // 4 != source * 37 + tile:
        raise ValueError(f"Call {action} by seat {actor} disagrees with discard source or tile.")


def override_limit(
    seat: int, trigger: int, following: int | None, summary: Sequence[int] = (),
) -> int:
    """Exclusive upper bound for lower-priority calls, or zero for an ordinary skip.

    Pass a summary only at the end of this round's observed public history.
    A later discard, even by the same player, cannot resolve this decision.
    """
    if not 5 <= trigger < 597:
        return 0
    if following is not None:
        if 957 <= following < 1881:
            _, actor, action = decode_public_action(following)
            if actor != seat:
                check_call_source(trigger, actor, action)
                return PON  # pon and open kan have equal priority
        return 0
    for code in summary:
        if 4 <= code <= 15:
            winner, index = divmod(code - 4, 3)
            loser = index + int(index >= winner)
            if winner != seat and loser == (trigger - 5) // 148:
                return RON
    return 0


def compatible_calls(candidates: Tensor, limits: Tensor) -> Tensor:
    return (candidates >= CHI) & (candidates < limits.unsqueeze(-1))
