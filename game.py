"""Game rules and the AI opponent."""

import random
from collections import Counter, defaultdict

from config import CLASS_NAMES

BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}   # key beats value
COUNTER_MOVE = {loser: winner for winner, loser in BEATS.items()}   # move that beats key


def decide_winner(player: str, ai: str) -> str:
    """Return 'player', 'ai' or 'draw'."""
    if player == ai:
        return "draw"
    return "player" if BEATS[player] == ai else "ai"


class AIOpponent:
    """AI opponent: 'random' mode, or 'smart' mode that predicts the player's next move."""

    def __init__(self, mode: str = "smart", explore: float = 0.2):
        """Create the opponent; `explore` is the chance of a random move in smart mode."""
        self.mode, self.explore = mode, explore
        self.history: list[str] = []
        self.transitions: dict[str, Counter] = defaultdict(Counter)
        self.last_reason = ""

    def toggle_mode(self) -> str:
        """Switch between smart and random mode."""
        self.mode = "random" if self.mode == "smart" else "smart"
        return self.mode

    def choose(self) -> str:
        """Pick the AI's move (before seeing the player's move)."""
        if self.mode == "random" or len(self.history) < 3 or random.random() < self.explore:
            self.last_reason = "random"
            return random.choice(CLASS_NAMES)
        after_last = self.transitions[self.history[-1]]
        counts = after_last if after_last else Counter(self.history)
        predicted = counts.most_common(1)[0][0]
        self.last_reason = f"expects {predicted}"
        return COUNTER_MOVE[predicted]

    def observe(self, player_move: str) -> None:
        """Record the player's move to learn their patterns."""
        if self.history:
            self.transitions[self.history[-1]][player_move] += 1
        self.history.append(player_move)

    def reset(self):
        """Forget the player's history."""
        self.history.clear()
        self.transitions.clear()
