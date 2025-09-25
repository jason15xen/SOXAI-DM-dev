from enum import IntEnum

class IntervalTime(IntEnum):
    ONE_MINUTE = 1
    FIVE_MINUTES = 5

    def get_seconds(self) -> int:
        return self.value * 60

    def get_sample_rule(self) -> str:
        return f"{str(self.value)}min"
