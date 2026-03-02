"""
Custom Poker Bot — Sneak Peek Hold'em
======================================
All decisions are driven purely by win-probability estimate (0–1).

  prob >= 0.95  →  ALL-IN  (max raise)
  prob >= 0.70  →  Raise big  (~3.5× BB)
  prob >= 0.50  →  Raise small / Call  (~2× BB)
  prob >= 0.40  →  Call (pot-odds check); no aggression
  prob >= 0.15  →  Check/call cheaply UNTIL opp raises, then fold
  prob <  0.15  →  Fold immediately
"""

# NOTE: pkbot.* is a local package bundled with the engine.
# IDE may flag the imports as unresolved — they work fine at runtime.
from pkbot.actions import ActionFold, ActionCall, ActionCheck, ActionRaise, ActionBid  # type: ignore[import]
from pkbot.states import GameInfo, PokerState   # type: ignore[import]
from pkbot.base import BaseBot                  # type: ignore[import]
from pkbot.runner import parse_args, run_bot    # type: ignore[import]

import random
import itertools
from collections import Counter

# ============================================================
# CONSTANTS
# ============================================================

RANKS     = '23456789TJQKA'
SUITS     = 'cdhs'
RANK_VAL  = {r: i for i, r in enumerate(RANKS)}   # '2'→0 … 'A'→12
BIG_BLIND = 20

# ── Win-probability thresholds ───────────────────────────────
PROB_ALLIN          = 0.95   # all-in
PROB_BIG_RAISE      = 0.70   # large raise
PROB_SMALL_RAISE    = 0.50   # small raise / call
PROB_CALL_PASSIVE   = 0.40   # call only if pot-odds justify it
PROB_FOLD           = 0.15   # below this → fold immediately

# ── Auction bid fractions (by probability tier) ──────────────
AUC_TIER_A_MIN  = 0.60   # prob >= 0.70 → bid 60–80% of stack
AUC_TIER_A_MAX  = 0.80
AUC_TIER_B_MIN  = 0.25   # prob 0.50–0.70 → bid 25–45%
AUC_TIER_B_MAX  = 0.45
AUC_TIER_C_MIN  = 0.05   # prob 0.15–0.50 → bid 5–20%
AUC_TIER_C_MAX  = 0.20
AUC_TIER_D      = 0.05   # prob < 0.15 → minimal bid

# ── Monte Carlo timing ───────────────────────────────────────
TIME_RESERVE    = 4.0    # always keep ≥ this many seconds in the bank
MC_TIME_FRAC    = 0.12   # use at most this fraction of usable time per action
MC_SIMS_MIN     = 50
MC_SIMS_MAX     = 800
MC_SIMS_AUCTION = 200    # fixed budget for auction (must be quick)

# ── Pre-flop score parameters ────────────────────────────────
PF_PAIR_BASE      = 0.58
PF_HIGHCARD_SCALE = 0.75
PF_SUITED_BONUS   = 0.06
PF_CONNECT_SCALE  = 0.12


# ============================================================
# CARD HELPERS
# ============================================================

def card_rank(card):
    return RANK_VAL[card[0]]

def card_suit(card):
    return card[1]

def full_deck():
    return [r + s for r in RANKS for s in SUITS]


# ============================================================
# PRE-FLOP STRENGTH SCORE  (0 → 1)
# ============================================================

def preflop_score(hand):
    """
    Chen-style heuristic score for a 2-card starting hand.
    Returns a float in [0, 1].  Used only pre-flop (no board yet).
    """
    if len(hand) < 2:
        return 0.50

    r1, r2 = card_rank(hand[0]), card_rank(hand[1])
    s1, s2 = card_suit(hand[0]), card_suit(hand[1])

    high    = max(r1, r2)
    low_r   = min(r1, r2)
    suited  = (s1 == s2)
    is_pair = (r1 == r2)

    if is_pair:
        score = PF_PAIR_BASE + (high / 12.0) * 0.27
    else:
        score  = (high / 12.0) * PF_HIGHCARD_SCALE
        gap    = high - low_r
        score += (1.0 - gap / 12.0) * PF_CONNECT_SCALE
        if suited:
            score += PF_SUITED_BONUS

    return min(max(score, 0.0), 1.0)


# ============================================================
# 5-CARD HAND EVALUATOR
# ============================================================

def hand_rank(five_cards):
    """
    Returns a comparable tuple for a 5-card hand.
    Category 0 (high card) → 8 (straight flush).
    """
    ranks: list[int] = [card_rank(c) for c in five_cards]
    ranks.sort(reverse=True)
    suits = [card_suit(c) for c in five_cards]

    is_flush    = (len(set(suits)) == 1)
    is_straight = (len(set(ranks)) == 5 and (ranks[0] - ranks[4]) == 4)

    # Wheel: A-2-3-4-5
    if set(ranks) == {12, 0, 1, 2, 3}:
        is_straight = True
        ranks = [3, 2, 1, 0, -1]

    cnt: Counter[int] = Counter(ranks)  # type: ignore[call-overload]
    freq   = sorted(cnt.values(), reverse=True)
    groups = sorted(cnt.keys(), key=lambda r: (cnt[r], r), reverse=True)

    if is_straight and is_flush:
        return (8, ranks)
    if list(freq) == [4, 1]:
        return (7, groups)
    if list(freq) == [3, 2]:
        return (6, groups)
    if is_flush:
        return (5, ranks)
    if is_straight:
        return (4, ranks)
    if freq[0] == 3:
        return (3, groups)
    if len(freq) >= 2 and freq[0] == 2 and freq[1] == 2:
        return (2, groups)
    if freq[0] == 2:
        return (1, groups)
    return (0, ranks)


def compare_hand_rank(a: tuple, b: tuple) -> int:
    """
    Compare two hand-rank tuples returned by hand_rank().
    Each tuple is (category: int, tiebreakers: list[int]).

    Returns:
        1  if a beats b
       -1  if b beats a
        0  if they are exactly tied
    """
    cat_a, tb_a = a[0], a[1]
    cat_b, tb_b = b[0], b[1]

    # 1. Compare hand category (straight flush > four-of-a-kind > … > high card)
    if cat_a != cat_b:
        return 1 if cat_a > cat_b else -1

    # 2. Same category — compare tiebreaker lists element by element
    for va, vb in zip(tb_a, tb_b):
        if va != vb:
            return 1 if va > vb else -1

    return 0   # completely tied


def best_of_seven(hole: list, board: list) -> tuple:
    """Best 5-card rank out of all combinations of hole + board cards."""
    all_c = hole + board
    if len(all_c) < 5:
        return (0, [])   # not enough cards — return worst possible rank
    best: tuple = ()
    for combo in itertools.combinations(all_c, 5):
        r = hand_rank(list(combo))
        if not best or compare_hand_rank(r, best) > 0:
            best = r
    return best


# ============================================================
# MONTE CARLO WIN-PROBABILITY ESTIMATOR
# ============================================================

def win_probability(my_hand, board, opp_known, n_sims=400):
    """
    Estimates P(win) by simulating n_sims random run-outs.
    Returns a float in [0, 1].

    my_hand   : list of 2 card strings, e.g. ['Ah', 'Kd']
    board     : list of 0–5 community card strings
    opp_known : list of opponent cards already revealed (0, 1, or 2)
    n_sims    : number of Monte Carlo trials
    """
    known      = set(my_hand + board + opp_known)
    deck       = [c for c in full_deck() if c not in known]

    need_board = 5 - len(board)
    need_opp   = 2 - len(opp_known)
    need_total = need_board + need_opp

    if need_total > len(deck):
        return 0.50   # edge case — return even odds

    wins = 0
    ties = 0

    for _ in range(n_sims):
        sample: list[str] = list(random.sample(deck, need_total))  # type: ignore[assignment]
        sim_board = board + list(sample[:need_board])  # type: ignore[index]
        sim_opp   = opp_known + list(sample[need_board:])  # type: ignore[index]

        my_rank  = best_of_seven(my_hand, sim_board)
        opp_rank = best_of_seven(sim_opp, sim_board)

        cmp = compare_hand_rank(my_rank, opp_rank)
        if cmp > 0:
            wins += 1
        elif cmp == 0:
            ties += 1

    if n_sims == 0:
        return 0.50
    return (wins + 0.5 * ties) / n_sims


# ============================================================
# BOT PLAYER
# ============================================================

class Player(BaseBot):
    """
    Pure probability-driven Sneak Peek Hold'em bot.

    No opponent modelling — every decision comes solely from the
    current win-probability estimate:

        prob >= 0.95  →  all-in
        prob >= 0.70  →  raise big
        prob >= 0.50  →  raise small / call
        prob >= 0.40  →  call if pot-odds justify it
        prob >= 0.15  →  check/call cheaply; fold the moment opp raises
        prob <  0.15  →  fold immediately
    """

    # ─────────────────────────── lifecycle ────────────────────────────────

    def __init__(self):
        super().__init__()
        self._prob        = 0.50   # current win-probability estimate
        self._street_last = ''     # street on which prob was last computed

    def on_hand_start(self, game_info, current_state):
        """Reset per-hand state and compute pre-flop score."""
        self._prob        = preflop_score(current_state.my_hand)
        self._street_last = 'pre-flop'

        print(f"[Hand {game_info.round_num:4d}] "
              f"cards={current_state.my_hand}  "
              f"preflop_prob={self._prob:.3f}  "
              f"bankroll={game_info.bankroll:+d}  "
              f"time_left={game_info.time_bank:.1f}s")

    def on_hand_end(self, game_info, current_state):
        """Log hand result."""
        print(f"[Hand {game_info.round_num:4d}] END  "
              f"payoff={current_state.payoff:+d}  "
              f"opp_cards={current_state.opp_revealed_cards}")

    # ─────────────────────────── main decision ────────────────────────────

    def get_move(self, game_info, current_state):
        """
        Called every time the engine needs an action.
        Re-computes win probability when the street changes, then
        delegates to the auction or betting handler.
        """
        street    = current_state.street
        time_left = game_info.time_bank

        # Re-compute probability whenever the street advances
        if street != self._street_last:
            self._prob        = self._compute_prob(current_state, time_left)
            self._street_last = street

        if street == 'auction':
            return self._auction_move(current_state)

        return self._betting_move(current_state, self._prob)

    # ─────────────────────────── auction ──────────────────────────────────

    def _auction_move(self, state):
        """
        Tiered auction bidding based purely on current win probability.

          prob >= 0.70  → TIER A: bid to WIN  (60–80% of stack)
          prob >= 0.50  → TIER B: moderate    (25–45% of stack)
          prob >= 0.15  → TIER C: small       (5–20% of stack)
          prob <  0.15  → TIER D: minimal     (5% of stack)
        """
        prob = self._prob

        if prob >= 0.70:
            scale    = (prob - 0.70) / 0.30               # 0→1 as prob goes 0.70→1.0
            bid_frac = AUC_TIER_A_MIN + scale * (AUC_TIER_A_MAX - AUC_TIER_A_MIN)
            tier     = 'A (BID TO WIN)'

        elif prob >= 0.50:
            scale    = (prob - 0.50) / 0.20               # 0→1 as prob goes 0.50→0.70
            bid_frac = AUC_TIER_B_MIN + scale * (AUC_TIER_B_MAX - AUC_TIER_B_MIN)
            tier     = 'B (moderate)'

        elif prob >= 0.15:
            scale    = (prob - 0.15) / 0.35               # 0→1 as prob goes 0.15→0.50
            bid_frac = AUC_TIER_C_MIN + scale * (AUC_TIER_C_MAX - AUC_TIER_C_MIN)
            tier     = 'C (small)'

        else:
            bid_frac = AUC_TIER_D
            tier     = 'D (minimal)'

        bid_chips = max(1, int(bid_frac * state.my_chips))

        print(f"  [AUCTION] tier={tier}  prob={prob:.3f}  "
              f"bid_frac={bid_frac:.3f}  bid={bid_chips}/{state.my_chips} chips")
        return ActionBid(bid_chips)

    # ─────────────────────────── betting ──────────────────────────────────

    def _betting_move(self, state, prob):
        """
        Pure probability-threshold decision tree.

          prob >= 0.95  → all-in (max raise)
          prob >= 0.70  → big raise  (~3.5× BB)
          prob >= 0.50  → small raise / call  (~2× BB)
          prob >= 0.40  → call if pot-odds justify it, else fold
          prob >= 0.15  → check freely; call only if cost <= BB (no raise yet);
                          fold the moment opponent puts in real money
          prob <  0.15  → fold immediately
        """
        facing_bet = state.can_act(ActionCall)

        print(f"  [{state.street:8s}] prob={prob:.3f}  "
              f"pot={state.pot}  cost={state.cost_to_call}")

        # ── TIER 1: prob >= 95% → ALL-IN ─────────────────────────────────
        if prob >= PROB_ALLIN:
            if state.can_act(ActionRaise):
                _, max_raise = state.raise_bounds
                print(f"    → ALL-IN  (max_raise={max_raise})")
                return ActionRaise(max_raise)
            if state.can_act(ActionCall):
                return ActionCall()
            return ActionCheck()

        # ── TIER 2: prob >= 70% → RAISE BIG ─────────────────────────────
        if prob >= PROB_BIG_RAISE:
            if state.can_act(ActionRaise):
                amount = self._raise_sized(state, multiplier=3.5)
                print(f"    → BIG RAISE  amount={amount}")
                return ActionRaise(amount)
            if state.can_act(ActionCall):
                return ActionCall()
            return ActionCheck()

        # ── TIER 3: prob >= 50% → SMALL RAISE / CALL ─────────────────────
        if prob >= PROB_SMALL_RAISE:
            if state.can_act(ActionRaise):
                amount = self._raise_sized(state, multiplier=2.0)
                print(f"    → SMALL RAISE  amount={amount}")
                return ActionRaise(amount)
            if state.can_act(ActionCall):
                return ActionCall()
            return ActionCheck()

        # ── TIER 4: prob >= 40% → CALL if pot-odds justify ───────────────
        if prob >= PROB_CALL_PASSIVE:
            if facing_bet:
                if self._pot_odds_ok(state, prob):
                    print(f"    → CALL  (pot-odds OK)")
                    return ActionCall()
                else:
                    print(f"    → FOLD  (pot-odds not met)")
                    if state.can_act(ActionFold):
                        return ActionFold()
                    return ActionCheck()
            return ActionCheck()   # no bet → free check

        # ── TIER 5: prob >= 15% → stay in until opp raises ───────────────
        if prob >= PROB_FOLD:
            if facing_bet:
                # Fold if opponent has put in more than one blind (i.e. raised)
                if state.cost_to_call > BIG_BLIND:
                    print(f"    → FOLD  (15–40% prob, opp raised — getting out)")
                    if state.can_act(ActionFold):
                        return ActionFold()
                    return ActionCheck()
                else:
                    print(f"    → CALL  (15–40% prob, blind-level bet — staying cheaply)")
                    return ActionCall()
            print(f"    → CHECK  (15–40% prob, free look)")
            return ActionCheck()

        # ── TIER 6: prob < 15% → FOLD IMMEDIATELY ────────────────────────
        print(f"    → FOLD IMMEDIATELY  (prob={prob:.3f})")
        if state.can_act(ActionFold):
            return ActionFold()
        return ActionCheck()   # BB can't fold pre-flop option

    # ─────────────────────────── helpers ─────────────────────────────────

    def _compute_prob(self, state, time_left):
        """
        Win probability for the current state.
          Pre-flop  → fast heuristic score (no MC needed)
          Auction   → small fixed MC budget
          Post-flop → MC with a time-based budget
        """
        street    = state.street
        my_hand   = state.my_hand
        board     = state.board
        opp_known = state.opp_revealed_cards

        if street == 'pre-flop':
            return preflop_score(my_hand)

        if street == 'auction':
            return win_probability(my_hand, board, opp_known,
                                   n_sims=MC_SIMS_AUCTION)

        # All post-flop streets (flop / turn / river)
        n = self._sim_budget(time_left)
        return win_probability(my_hand, board, opp_known, n_sims=n)

    def _sim_budget(self, time_left):
        """
        Number of MC simulations to run, capped so we always keep
        TIME_RESERVE seconds in the bank.
        """
        if time_left <= TIME_RESERVE:
            return MC_SIMS_MIN
        usable = (time_left - TIME_RESERVE) * MC_TIME_FRAC
        n = int(usable * 900)   # ~900 sims/sec conservative estimate
        return max(MC_SIMS_MIN, min(n, MC_SIMS_MAX))

    def _raise_sized(self, state, multiplier):
        """Raise amount = my_wager + multiplier × BB, clamped to legal range."""
        min_r, max_r = state.raise_bounds
        target = int(state.my_wager + BIG_BLIND * multiplier)
        return max(min_r, min(target, max_r))

    def _pot_odds_ok(self, state, prob):
        """
        True if our win probability beats the pot-odds break-even point.
        Break-even = cost_to_call / (pot + cost_to_call).
        """
        cost = state.cost_to_call
        pot  = state.pot
        if cost <= 0:
            return True
        break_even = cost / (pot + cost + 1e-9)
        return prob >= break_even


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == '__main__':
    run_bot(Player(), parse_args())
