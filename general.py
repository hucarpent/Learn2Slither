class General:
    DEFAULT_SESSIONS = 100
    DEFAULT_MODE = "auto"
    DEFAULT_AGENT_MODE = "train"
    VALID_MODES = ["auto", "manual"]
    VALID_AGENT_MODES = ["train", "test"]

    def __init__(self):
        self.sessions = self.DEFAULT_SESSIONS
        self.mode = self.DEFAULT_MODE

    def validate(self, params):
        errors = {key: "" for key in params.keys()}

        if "sessions" in params:
            try:
                value = int(params["sessions"])
                self.sessions = value
                if value < 1:
                    errors["sessions"] = "must be ≥ 1"
            except ValueError:
                errors["sessions"] = "must be an int"

        if "mode" in params:
            if params["mode"] not in self.VALID_MODES:
                errors["mode"] = f"must be one of {self.VALID_MODES}"
            else:
                self.mode = params["mode"]

        if "step_interval" in params:
            try:
                value = float(params["step_interval"])
                if value < 0:
                    errors["step_interval"] = "must be ≥ 0"
            except ValueError:
                errors["step_interval"] = "must be a number"

        if "agent_mode" in params:
            if params["agent_mode"] not in self.VALID_AGENT_MODES:
                errors["agent_mode"] = (
                    f"must be one of {self.VALID_AGENT_MODES}"
                )

        return errors
