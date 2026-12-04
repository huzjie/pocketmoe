"""Exception types. Every one carries a machine-readable code."""


class PocketMoeError(Exception):
    code = "pocketmoe.error"

    def __init__(self, message, **context):
        super(PocketMoeError, self).__init__(message)
        self.message = message
        self.context = context

    def to_dict(self):
        return {"code": self.code, "message": self.message, "context": self.context}


class BudgetError(PocketMoeError):
    code = "pocketmoe.budget"


class SpecError(PocketMoeError):
    code = "pocketmoe.spec"


class ConfigError(PocketMoeError):
    code = "pocketmoe.config"


class SandboxError(PocketMoeError):
    code = "pocketmoe.sandbox"


class ProtocolError(PocketMoeError):
    code = "pocketmoe.protocol"


class BackendError(PocketMoeError):
    code = "pocketmoe.backend"
