"""Forward legacy module imports without duplicating implementations."""

from importlib import import_module
import sys
from types import ModuleType


class _LegacyModule(ModuleType):
    def __getattribute__(self, name):
        if name == "__dict__":
            try:
                target = super().__getattribute__("_legacy_target")
            except AttributeError:
                pass  # The forwarding target has not been installed yet.
            else:
                # Introspection and patching must see the same namespace that
                # setattr forwards to, including dictionary-based restoration.
                return target.__dict__
        return super().__getattribute__(name)

    def __getattr__(self, name):
        if self._legacy_command and name == self._legacy_command[0]:
            module, function = self._legacy_command[1].split(":")
            return getattr(import_module(f"confoundry._cli.{module}"), function)
        return getattr(self._legacy_target, name)

    def __setattr__(self, name, value):
        if name.startswith("__") or name in {"_legacy_target", "_legacy_command"}:
            super().__setattr__(name, value)
        else:
            setattr(self._legacy_target, name, value)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(dir(self._legacy_target)))

    def __delattr__(self, name):
        if name.startswith("__") or name in {"_legacy_target", "_legacy_command"}:
            super().__delattr__(name)
        else:
            delattr(self._legacy_target, name)


def redirect(name, implementation, command=None):
    """Preserve old imports, patched globals, and ``python -m`` entry points."""
    if name == "__main__":
        if command is None:
            return
        module, function = command[1].split(":")
        getattr(import_module(f"confoundry._cli.{module}"), function)()
        return
    module = sys.modules[name]
    module.__class__ = _LegacyModule
    module._legacy_target = import_module(f"confoundry.{implementation}")
    module._legacy_command = command
    module.__all__ = [n for n in dir(module._legacy_target) if not n.startswith("_")]
    if command:
        module.__all__.append(command[0])
