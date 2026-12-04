"""Token budget bookkeeping.

On device the budget is the product: 30 tok/s means a 2048-token answer takes 68
seconds, so "how many tokens may this turn use" is a UX decision, not a detail.
The tracker is deliberately boring: it charges, refuses, and reports.
"""
from ..core.errors import BudgetError


class BudgetTracker(object):
    def __init__(self, total_tokens, reserved_answer=256):
        self.total = int(total_tokens)
        self.reserved_answer = int(reserved_answer)
        self.spent = 0
        self.log = []

    @property
    def remaining(self):
        return max(0, self.total - self.spent)

    @property
    def spendable(self):
        return max(0, self.remaining - self.reserved_answer)

    def charge(self, n, reason="think"):
        n = int(n)
        if n > self.remaining:
            raise BudgetError("budget exhausted", requested=n, remaining=self.remaining,
                              reason=reason)
        self.spent += n
        self.log.append({"reason": reason, "tokens": n, "spent": self.spent})
        return self.spent

    def try_charge(self, n, reason="think"):
        if int(n) > self.remaining:
            return False
        self.charge(n, reason)
        return True

    def describe(self):
        return {"total": self.total, "spent": self.spent, "remaining": self.remaining,
                "reserved_answer": self.reserved_answer, "log": list(self.log)}
