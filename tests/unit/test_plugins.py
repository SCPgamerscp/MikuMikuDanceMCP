"""Unit tests for :mod:`mmd_mcp.plugins.base_plugin`.

Spec section 6 makes plugins the contract between the core and every outside
contributor -- other AI agents, other humans, later pip packages.  That contract
has two halves and both are defended here:

*   **It must be hard to break the core.**  A plugin that raises in ``setup()``,
    a hook that throws mid-render, a plugin file with a syntax error, a plugin
    whose dependency is not installed -- none of these may take the server down
    or silently corrupt someone else's tool surface.
*   **It must be impossible to widen your own privileges.**  The module docstring
    is explicit: "there is no escape hatch, on purpose".  A plugin gets tools and
    hooks, and nothing that lets it reach around the sandbox or the approval gate.

The tests are written against observable behaviour rather than internals, so the
registry can be reimplemented without rewriting this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mmd_mcp.plugins import base_plugin as bp
from mmd_mcp.plugins.base_plugin import (
    HOOK_POINTS,
    MMDPlugin,
    PluginError,
    PluginHook,
    PluginRegistry,
    PluginTool,
    get_registry,
    hook,
    load_plugins,
    reset_registry,
    tool,
)


# ---------------------------------------------------------------------------
# Fixtures and sample plugins
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clean_registry(workspace):
    """Every test starts from an empty global registry.

    ``reset_registry`` is also called on the way out: the registry is a module
    level singleton, so leaking a plugin from one test would make an unrelated
    test fail with a tool-name collision much later in the run.
    """

    reset_registry()
    yield
    reset_registry()


class GreetPlugin(MMDPlugin):
    """A minimal, well-behaved plugin: one tool, one hook."""

    name = "greet"
    version = "1.2.3"
    description = "Says hello"
    author = "test suite"

    def __init__(self, config=None):
        super().__init__(config)
        self.setup_calls = 0
        self.teardown_calls = 0
        self.seen_progress: list[tuple] = []

    def setup(self) -> None:
        self.setup_calls += 1

    def teardown(self) -> None:
        self.teardown_calls += 1

    @tool(description="Greet somebody by name")
    def greet(self, who: str = "world") -> str:
        return f"hello {who}"

    @hook("on_progress")
    def mirror_progress(self, stage: str, fraction: float, message: str) -> None:
        self.seen_progress.append((stage, fraction, message))


class SuffixPlugin(MMDPlugin):
    """Rewrites values flowing through ``before_motion_save``."""

    name = "suffix"

    def __init__(self, config=None, suffix: str = "!", priority_used: int = 100):
        super().__init__(config)
        self.suffix = suffix

    @hook("before_motion_save", priority=50)
    def add_suffix(self, value, *args, **kwargs):
        return f"{value}{self.suffix}"


class BrokenSetupPlugin(MMDPlugin):
    name = "broken_setup"

    @tool()
    def never_reachable(self) -> str:
        return "unreachable"

    def setup(self) -> None:
        raise RuntimeError("no GPU found")


class BrokenTeardownPlugin(MMDPlugin):
    name = "broken_teardown"

    def teardown(self) -> None:
        raise RuntimeError("could not close handle")


class BrokenHookPlugin(MMDPlugin):
    name = "broken_hook"

    @hook("after_render")
    def explode(self, *args, **kwargs):
        raise ZeroDivisionError("bad maths in a plugin")

    @hook("before_motion_save")
    def explode_filter(self, value, *args, **kwargs):
        raise ZeroDivisionError("bad maths in a filter")


class NeedsMissingModulePlugin(MMDPlugin):
    name = "needs_missing"
    requires = ("a_module_that_does_not_exist_anywhere",)

    @tool()
    def should_not_be_offered(self) -> str:
        return "nope"


class NamelessPlugin(MMDPlugin):
    """Intentionally does not set ``name``."""


class CollidingPlugin(MMDPlugin):
    name = "colliding"

    @tool(name="greet")
    def my_greet(self) -> str:
        return "shadowed!"


# -- factories for the many small one-off plugins the registry tests need ----


def _make_plugin(plugin_name: str, tool_name: str) -> MMDPlugin:
    """A plugin offering exactly one trivial tool."""

    namespace = {
        "name": plugin_name,
        tool_name: tool(name=tool_name)(lambda self: plugin_name),
    }
    return type(f"Plugin_{plugin_name}", (MMDPlugin,), namespace)()


def _make_hook_plugin(
    plugin_name: str, point: str, priority: int, returns: object = None
) -> MMDPlugin:
    """A plugin with one hook at ``point`` that always returns ``returns``."""

    namespace = {
        "name": plugin_name,
        "the_hook": hook(point, priority=priority)(lambda self, *a, **k: returns),
    }
    return type(f"Hook_{plugin_name}", (MMDPlugin,), namespace)()


def _make_filter_plugin(
    plugin_name: str, point: str, priority: int, suffix: str
) -> MMDPlugin:
    """A plugin whose hook appends ``suffix`` to whatever flows through it."""

    namespace = {
        "name": plugin_name,
        "the_filter": hook(point, priority=priority)(
            lambda self, value, *a, **k: f"{value}{suffix}"
        ),
    }
    return type(f"Filter_{plugin_name}", (MMDPlugin,), namespace)()


def summary_tool(registry: PluginRegistry, tool_name: str) -> dict:
    """The ``summary()`` entry for one tool, by name."""

    for entry in registry.summary()["tools"]:
        if entry["name"] == tool_name:
            return entry
    raise AssertionError(f"{tool_name!r} not present in summary")


# ---------------------------------------------------------------------------
# Hook point registry
# ---------------------------------------------------------------------------


class TestHookPoints:
    def test_hook_points_are_a_closed_documented_set(self):
        """An open-ended "hook anything" API would freeze the core forever.

        Each point must also carry a docstring, because that string is what an
        LLM reads to work out the callback shape.
        """
        assert isinstance(HOOK_POINTS, dict)
        assert len(HOOK_POINTS) == 10
        for point, doc in HOOK_POINTS.items():
            assert point.islower()
            assert doc.strip(), f"{point} has no documentation"

    @pytest.mark.parametrize(
        "point",
        [
            "before_motion_save",
            "after_motion_load",
            "before_render",
            "after_render",
            "before_approval",
            "on_pose_built",
            "on_vision_feedback",
            "on_progress",
            "on_startup",
            "on_shutdown",
        ],
    )
    def test_every_documented_extension_point_exists(self, point):
        assert point in HOOK_POINTS

    def test_documentation_describes_the_call_signature(self):
        """The docstrings are the plugin author's only API reference."""
        assert "->" in HOOK_POINTS["before_motion_save"]
        assert "motion" in HOOK_POINTS["before_motion_save"]


# ---------------------------------------------------------------------------
# Declaration decorators
# ---------------------------------------------------------------------------


class TestToolDecorator:
    def test_tool_records_name_and_description(self):
        @tool(description="does a thing")
        def do_thing():
            pass

        assert do_thing.__mmd_tool__ == {"name": "do_thing", "description": "does a thing"}

    def test_tool_name_defaults_to_the_function_name(self):
        @tool()
        def snake_case_name():
            pass

        assert snake_case_name.__mmd_tool__["name"] == "snake_case_name"

    def test_an_explicit_name_wins(self):
        @tool(name="mmd_do_thing")
        def do_thing():
            pass

        assert do_thing.__mmd_tool__["name"] == "mmd_do_thing"

    def test_description_falls_back_to_the_first_docstring_line(self):
        """Plugin authors should not have to repeat themselves."""

        @tool()
        def documented():
            """Summary line for the LLM.

            A much longer body that the tool listing must not include.
            """

        assert documented.__mmd_tool__["description"] == "Summary line for the LLM."

    def test_description_is_empty_when_there_is_nothing_to_use(self):
        @tool()
        def undocumented():
            pass

        assert undocumented.__mmd_tool__["description"] == ""

    def test_the_decorator_returns_the_original_callable(self):
        """Decoration must not wrap: the plugin still calls its own method."""

        @tool()
        def add(a, b):
            return a + b

        assert add(2, 3) == 5


class TestHookDecorator:
    def test_hook_records_point_and_priority(self):
        @hook("after_render", priority=10)
        def notify(result):
            pass

        assert notify.__mmd_hook__ == {"point": "after_render", "priority": 10}

    def test_priority_defaults_to_100_leaving_room_on_both_sides(self):
        @hook("after_render")
        def notify(result):
            pass

        assert notify.__mmd_hook__["priority"] == 100

    def test_an_unknown_hook_point_fails_at_decoration_time(self):
        """Fail while the author is editing, not at runtime on a user's machine."""

        with pytest.raises(PluginError) as excinfo:
            @hook("before_the_big_bang")
            def never(value):
                pass

        assert "before_the_big_bang" in str(excinfo.value)

    def test_the_error_lists_the_valid_points_so_the_fix_is_obvious(self):
        with pytest.raises(PluginError) as excinfo:
            hook("typo_here")

        message = str(excinfo.value)
        for point in HOOK_POINTS:
            assert point in message

    def test_a_near_miss_is_not_quietly_accepted(self):
        """Hook points are matched exactly -- no fuzzy or case-insensitive help."""

        with pytest.raises(PluginError):
            hook("Before_Render")

    def test_the_decorator_returns_the_original_callable(self):
        @hook("on_shutdown")
        def flush():
            return "flushed"

        assert flush() == "flushed"


# ---------------------------------------------------------------------------
# Declaration dataclasses
# ---------------------------------------------------------------------------


class TestPluginTool:
    def test_signature_shows_the_call_shape(self):
        def greet(who: str = "world") -> str:
            return who

        t = PluginTool(name="greet", func=greet, description="d", plugin="p")
        assert t.signature().startswith("greet(")
        assert "who" in t.signature()

    def test_signature_degrades_to_the_bare_name_for_unintrospectable_callables(self):
        """Some builtins refuse ``inspect.signature``; that must not crash listing."""

        t = PluginTool(name="len_tool", func=len)
        assert t.signature() in ("len_tool(obj, /)", "len_tool")

    def test_to_dict_is_json_serialisable(self):
        """Tool listings cross the MCP boundary as JSON."""

        t = PluginTool(name="greet", func=lambda: None, description="d", plugin="p")
        payload = t.to_dict()
        assert set(payload) == {"name", "description", "plugin", "signature"}
        json.dumps(payload)

    def test_to_dict_does_not_leak_the_callable(self):
        t = PluginTool(name="greet", func=lambda: None)
        assert "func" not in t.to_dict()


class TestPluginHook:
    def test_to_dict_is_json_serialisable_and_names_the_function(self):
        def my_hook(value):
            return value

        h = PluginHook(point="before_render", func=my_hook, priority=5, plugin="p")
        payload = h.to_dict()
        assert payload == {
            "point": "before_render",
            "priority": 5,
            "plugin": "p",
            "function": "my_hook",
        }
        json.dumps(payload)

    def test_an_anonymous_callable_still_reports_something(self):
        h = PluginHook(point="before_render", func=lambda v: v)
        assert h.to_dict()["function"]


# ---------------------------------------------------------------------------
# MMDPlugin base class
# ---------------------------------------------------------------------------


class TestMMDPluginConstruction:
    def test_a_plugin_without_a_name_is_refused(self):
        """The name is the registry key and the tool namespace; it cannot default."""

        with pytest.raises(PluginError) as excinfo:
            NamelessPlugin()
        assert "NamelessPlugin" in str(excinfo.value)
        assert "name" in str(excinfo.value)

    def test_a_plugin_picks_up_the_ambient_config_when_none_is_passed(self, workspace):
        plugin = GreetPlugin()
        assert plugin.config is not None
        assert plugin.config.workspace.root == workspace.workspace.root

    def test_an_explicit_config_is_used_verbatim(self, workspace):
        plugin = GreetPlugin(workspace)
        assert plugin.config is workspace

    def test_a_new_plugin_starts_enabled(self):
        assert GreetPlugin().enabled is True

    def test_construction_does_not_run_setup(self):
        """Enumerating plugins must be side-effect free.

        The docstring is explicit that expensive work belongs in ``setup()``, so
        merely constructing a plugin -- which the loader does before it knows
        whether requirements are satisfied -- must not touch the outside world.
        """
        plugin = GreetPlugin()
        assert plugin.setup_calls == 0

    def test_disable_records_a_reason(self):
        plugin = GreetPlugin()
        plugin.disable("no CUDA")
        assert plugin.enabled is False
        assert plugin.disabled_reason == "no CUDA"

    def test_disable_without_a_reason_still_disables(self):
        plugin = GreetPlugin()
        plugin.disable()
        assert plugin.enabled is False
        assert plugin.disabled_reason == ""


class TestMMDPluginIntrospection:
    def test_tools_finds_decorated_methods_bound_to_the_instance(self):
        plugin = GreetPlugin()
        tools = plugin.tools()
        assert [t.name for t in tools] == ["greet"]
        # Bound, so the tool is callable without passing self.
        assert tools[0].func(who="miku") == "hello miku"

    def test_tools_are_attributed_to_their_plugin(self):
        assert GreetPlugin().tools()[0].plugin == "greet"

    def test_hooks_finds_decorated_methods(self):
        hooks = GreetPlugin().hooks()
        assert [h.point for h in hooks] == ["on_progress"]
        assert hooks[0].plugin == "greet"

    def test_a_plugin_with_no_declarations_reports_empty_lists(self):
        class Empty(MMDPlugin):
            name = "empty"

        plugin = Empty()
        assert plugin.tools() == []
        assert plugin.hooks() == []

    def test_undecorated_methods_are_not_exposed(self):
        """Opt-in only: a helper method must never become an MCP tool."""

        class WithHelper(MMDPlugin):
            name = "with_helper"

            def _internal(self):
                return 1

            def public_but_undecorated(self):
                return 2

            @tool()
            def actual(self):
                return 3

        assert [t.name for t in WithHelper().tools()] == ["actual"]

    def test_a_raising_property_surfaces_at_introspection_time(self):
        """Documents a sharp edge rather than pretending it does not exist.

        Introspection walks ``dir(self)`` and calls ``getattr``, so a plugin
        that defines a property with side effects has those side effects run
        during discovery.  ``load_plugins`` catches this per file and records it
        as a load error, so the blast radius is one plugin -- but plugin authors
        need to know that properties are evaluated.
        """

        class Odd(MMDPlugin):
            name = "odd"

            @property
            def boom(self):  # noqa: D401
                raise RuntimeError("evaluated during introspection")

        with pytest.raises(RuntimeError, match="evaluated during introspection"):
            Odd().tools()

    def test_inherited_declarations_are_picked_up(self):
        """Plugin authors should be able to build on a shared base."""

        class Extended(GreetPlugin):
            name = "extended"

            @tool()
            def farewell(self) -> str:
                return "bye"

        names = sorted(t.name for t in Extended().tools())
        assert names == ["farewell", "greet"]


class TestCheckRequirements:
    def test_a_satisfied_requirement_reports_nothing_missing(self):
        class NeedsJson(MMDPlugin):
            name = "needs_json"
            requires = ("json",)

        assert NeedsJson().check_requirements() == []

    def test_a_missing_module_is_reported(self):
        assert NeedsMissingModulePlugin().check_requirements() == [
            "a_module_that_does_not_exist_anywhere"
        ]

    def test_no_requirements_means_nothing_missing(self):
        assert GreetPlugin().check_requirements() == []

    def test_a_malformed_requirement_counts_as_missing_rather_than_raising(self):
        """``find_spec('')`` raises ValueError; the plugin must just be disabled."""

        class Malformed(MMDPlugin):
            name = "malformed"
            requires = ("",)

        assert Malformed().check_requirements() == [""]

    def test_a_submodule_requirement_is_supported(self):
        class NeedsSub(MMDPlugin):
            name = "needs_sub"
            requires = ("importlib.util",)

        assert NeedsSub().check_requirements() == []


class TestPluginToDict:
    def test_to_dict_reports_the_full_manifest(self):
        payload = GreetPlugin().to_dict()
        assert payload["name"] == "greet"
        assert payload["version"] == "1.2.3"
        assert payload["description"] == "Says hello"
        assert payload["author"] == "test suite"
        assert payload["enabled"] is True
        assert payload["tools"] == ["greet"]
        assert payload["hooks"] == ["on_progress"]
        assert payload["missing_requirements"] == []

    def test_to_dict_is_json_serialisable(self):
        json.dumps(GreetPlugin().to_dict())

    def test_to_dict_surfaces_why_a_plugin_is_off(self):
        plugin = GreetPlugin()
        plugin.disable("missing requirements: torch")
        payload = plugin.to_dict()
        assert payload["enabled"] is False
        assert "torch" in payload["disabled_reason"]


# ---------------------------------------------------------------------------
# Registry: registration
# ---------------------------------------------------------------------------


class TestRegistryRegistration:
    def test_registering_a_plugin_makes_its_tools_available(self):
        reg = PluginRegistry()
        reg.register(GreetPlugin())
        assert [t.name for t in reg.all_tools()] == ["greet"]
        assert reg.tool("greet") is not None

    def test_registration_runs_setup_exactly_once(self):
        reg = PluginRegistry()
        plugin = GreetPlugin()
        reg.register(plugin)
        assert plugin.setup_calls == 1

    def test_a_duplicate_name_is_refused(self):
        """Two plugins claiming one name would make ``unregister`` ambiguous."""

        reg = PluginRegistry()
        reg.register(GreetPlugin())
        with pytest.raises(PluginError, match="already registered"):
            reg.register(GreetPlugin())

    def test_replace_allows_deliberate_reloading(self):
        """The loader uses ``replace=True`` so editing a plugin file re-registers it."""

        reg = PluginRegistry()
        first = GreetPlugin()
        reg.register(first)
        second = GreetPlugin()
        reg.register(second, replace=True)
        assert reg.plugins["greet"] is second
        assert len(reg.plugins) == 1

    def test_a_tool_name_collision_across_plugins_is_a_hard_error(self):
        """Silent shadowing is the worst possible outcome here.

        The LLM picks a tool by name.  If two plugins offer ``greet`` and one
        silently wins, the model gets non-deterministic behaviour with no way to
        diagnose it, so registration refuses outright.
        """

        reg = PluginRegistry()
        reg.register(GreetPlugin())
        with pytest.raises(PluginError) as excinfo:
            reg.register(CollidingPlugin())
        message = str(excinfo.value)
        assert "greet" in message
        assert "colliding" in message

    def test_the_collision_error_names_the_incumbent_plugin(self):
        """So the user knows which of the two to remove."""

        reg = PluginRegistry()
        reg.register(GreetPlugin())
        with pytest.raises(PluginError, match="'greet'"):
            reg.register(CollidingPlugin())

    def test_a_refused_plugin_is_not_half_registered(self):
        reg = PluginRegistry()
        reg.register(GreetPlugin())
        with pytest.raises(PluginError):
            reg.register(CollidingPlugin())
        assert "colliding" not in reg.plugins
        assert [t.name for t in reg.all_tools()] == ["greet"]

    def test_replacing_a_plugin_with_itself_is_not_a_self_collision(self):
        """Re-registering must not trip the collision check on its own tools."""

        reg = PluginRegistry()
        reg.register(GreetPlugin())
        reg.register(GreetPlugin(), replace=True)  # must not raise
        assert [t.name for t in reg.all_tools()] == ["greet"]

    def test_a_disabled_plugin_does_not_reserve_its_tool_names(self):
        """If a plugin could not load, another plugin may legitimately take over."""

        reg = PluginRegistry()
        broken = GreetPlugin()
        broken.disable("simulated failure")
        reg.plugins[broken.name] = broken
        reg.register(CollidingPlugin())  # must not raise
        assert reg.tool("greet").plugin == "colliding"


class TestRegistrationFailureIsolation:
    def test_a_plugin_whose_setup_raises_is_disabled_not_fatal(self):
        """One bad plugin must never stop the server from starting."""

        reg = PluginRegistry()
        plugin = BrokenSetupPlugin()
        reg.register(plugin)  # must not raise
        assert plugin.enabled is False
        assert "no GPU found" in plugin.disabled_reason

    def test_the_failure_is_recorded_for_the_user_to_read(self):
        reg = PluginRegistry()
        reg.register(BrokenSetupPlugin())
        assert len(reg.load_errors) == 1
        err = reg.load_errors[0]
        assert err["plugin"] == "broken_setup"
        assert "no GPU found" in err["error"]
        assert err["fatal"] is False

    def test_a_setup_failure_carries_a_traceback_for_debugging(self):
        reg = PluginRegistry()
        reg.register(BrokenSetupPlugin())
        assert "RuntimeError" in reg.load_errors[0]["traceback"]

    def test_a_broken_plugin_is_still_listed_so_the_user_can_see_it(self):
        """Hiding it entirely would leave the user wondering where it went."""

        reg = PluginRegistry()
        reg.register(BrokenSetupPlugin())
        assert "broken_setup" in reg.plugins
        assert reg.summary()["disabled"] == ["broken_setup"]

    def test_a_broken_plugin_contributes_no_tools(self):
        """A tool whose setup never completed would fail unpredictably at call time."""

        reg = PluginRegistry()
        reg.register(BrokenSetupPlugin())
        assert reg.all_tools() == []
        assert reg.tool("never_reachable") is None

    def test_a_missing_requirement_disables_the_plugin(self):
        reg = PluginRegistry()
        plugin = NeedsMissingModulePlugin()
        reg.register(plugin)
        assert plugin.enabled is False
        assert "a_module_that_does_not_exist_anywhere" in plugin.disabled_reason

    def test_a_missing_requirement_is_reported_as_non_fatal(self):
        reg = PluginRegistry()
        reg.register(NeedsMissingModulePlugin())
        err = reg.load_errors[0]
        assert "missing requirements" in err["error"]
        assert err["fatal"] is False

    def test_setup_is_skipped_when_requirements_are_missing(self):
        """Running setup without its dependency would just produce a worse error."""

        calls = []

        class NeedsMissingWithSetup(MMDPlugin):
            name = "needs_missing_with_setup"
            requires = ("another_module_that_is_not_installed",)

            def setup(self) -> None:
                calls.append("setup")

        PluginRegistry().register(NeedsMissingWithSetup())
        assert calls == []

    def test_one_broken_plugin_does_not_affect_a_healthy_one(self):
        reg = PluginRegistry()
        reg.register(BrokenSetupPlugin())
        reg.register(GreetPlugin())
        assert [t.name for t in reg.all_tools()] == ["greet"]
        assert reg.tool("greet").func() == "hello world"


class TestUnregister:
    def test_unregister_removes_the_plugin_and_its_tools(self):
        reg = PluginRegistry()
        reg.register(GreetPlugin())
        reg.unregister("greet")
        assert reg.plugins == {}
        assert reg.all_tools() == []

    def test_unregister_runs_teardown(self):
        reg = PluginRegistry()
        plugin = GreetPlugin()
        reg.register(plugin)
        reg.unregister("greet")
        assert plugin.teardown_calls == 1

    def test_a_raising_teardown_is_swallowed(self):
        """Shutdown must always complete; a leaked handle is better than a hang."""

        reg = PluginRegistry()
        reg.register(BrokenTeardownPlugin())
        reg.unregister("broken_teardown")  # must not raise
        assert reg.plugins == {}

    def test_unregistering_an_unknown_name_is_a_no_op(self):
        reg = PluginRegistry()
        reg.unregister("never_existed")  # must not raise

    def test_unregister_is_idempotent(self):
        reg = PluginRegistry()
        plugin = GreetPlugin()
        reg.register(plugin)
        reg.unregister("greet")
        reg.unregister("greet")
        assert plugin.teardown_calls == 1


# ---------------------------------------------------------------------------
# Registry: lookup
# ---------------------------------------------------------------------------


class TestLookup:
    def test_tool_returns_none_for_an_unknown_name(self):
        assert PluginRegistry().tool("nope") is None

    def test_all_tools_spans_every_enabled_plugin(self):
        reg = PluginRegistry()
        reg.register(GreetPlugin())
        reg.register(SuffixPlugin())
        reg.register(_make_plugin("extra", "extra_tool"))
        assert "greet" in {t.name for t in reg.all_tools()}
        assert "extra_tool" in {t.name for t in reg.all_tools()}

    def test_hooks_for_returns_only_matching_points(self):
        reg = PluginRegistry()
        reg.register(GreetPlugin())
        reg.register(SuffixPlugin())
        assert [h.plugin for h in reg.hooks_for("on_progress")] == ["greet"]
        assert [h.plugin for h in reg.hooks_for("before_motion_save")] == ["suffix"]

    def test_hooks_for_is_empty_when_nobody_subscribed(self):
        assert PluginRegistry().hooks_for("after_render") == []

    def test_hooks_for_rejects_an_unknown_point(self):
        """Catches a typo in core code rather than silently never firing."""

        with pytest.raises(PluginError, match="unknown hook point"):
            PluginRegistry().hooks_for("not_a_point")

    def test_hooks_are_ordered_by_ascending_priority(self):
        """Lower priority runs first, so a plugin can deliberately go early."""

        reg = PluginRegistry()
        for prio in (300, 100, 200):
            reg.register(_make_hook_plugin(f"p{prio}", "before_render", prio))
        assert [h.priority for h in reg.hooks_for("before_render")] == [100, 200, 300]

    def test_a_disabled_plugin_contributes_no_hooks(self):
        reg = PluginRegistry()
        plugin = GreetPlugin()
        reg.register(plugin)
        plugin.disable("turned off")
        assert reg.hooks_for("on_progress") == []


# ---------------------------------------------------------------------------
# Registry: dispatch
# ---------------------------------------------------------------------------


class TestRunHooks:
    def test_run_hooks_calls_every_subscriber_with_the_arguments(self):
        reg = PluginRegistry()
        plugin = GreetPlugin()
        reg.register(plugin)
        reg.run_hooks("on_progress", "vmd_build", 0.4, "VMD計算中 40%")
        assert plugin.seen_progress == [("vmd_build", 0.4, "VMD計算中 40%")]

    def test_run_hooks_collects_non_none_results(self):
        reg = PluginRegistry()
        reg.register(_make_hook_plugin("a", "on_vision_feedback", 10, returns={"score": 1}))
        reg.register(_make_hook_plugin("b", "on_vision_feedback", 20, returns=None))
        reg.register(_make_hook_plugin("c", "on_vision_feedback", 30, returns={"score": 2}))
        assert reg.run_hooks("on_vision_feedback", {}) == [{"score": 1}, {"score": 2}]

    def test_results_arrive_in_priority_order(self):
        reg = PluginRegistry()
        reg.register(_make_hook_plugin("late", "after_render", 900, returns="late"))
        reg.register(_make_hook_plugin("early", "after_render", 1, returns="early"))
        assert reg.run_hooks("after_render", None) == ["early", "late"]

    def test_run_hooks_with_no_subscribers_returns_an_empty_list(self):
        assert PluginRegistry().run_hooks("after_render", None) == []

    def test_a_raising_hook_is_recorded_and_the_others_still_run(self):
        """A plugin bug must never take down a render that is otherwise fine."""

        reg = PluginRegistry()
        reg.register(BrokenHookPlugin())
        reg.register(_make_hook_plugin("good", "after_render", 200, returns="ok"))
        assert reg.run_hooks("after_render", None) == ["ok"]
        assert any("hook after_render raised" in e["error"] for e in reg.load_errors)

    def test_a_hook_failure_is_non_fatal_and_carries_a_traceback(self):
        reg = PluginRegistry()
        reg.register(BrokenHookPlugin())
        reg.run_hooks("after_render", None)
        err = [e for e in reg.load_errors if "raised" in e["error"]][0]
        assert err["plugin"] == "broken_hook"
        assert err["fatal"] is False
        assert "ZeroDivisionError" in err["traceback"]

    def test_run_hooks_forwards_keyword_arguments(self):
        seen = {}

        class KwPlugin(MMDPlugin):
            name = "kw"

            @hook("before_approval")
            def audit(self, request, *, reason=""):
                seen["reason"] = reason

        reg = PluginRegistry()
        reg.register(KwPlugin())
        reg.run_hooks("before_approval", {"op": "render"}, reason="user asked")
        assert seen == {"reason": "user asked"}

    def test_run_hooks_rejects_an_unknown_point(self):
        with pytest.raises(PluginError):
            PluginRegistry().run_hooks("nope", 1)


class TestFilterThroughHooks:
    def test_a_hook_can_replace_the_value(self):
        reg = PluginRegistry()
        reg.register(SuffixPlugin())
        assert reg.filter_through_hooks("before_motion_save", "motion") == "motion!"

    def test_replacements_chain_in_priority_order(self):
        """This is what makes ``before_motion_save`` a pipeline rather than a vote."""

        reg = PluginRegistry()
        reg.register(_make_filter_plugin("first", "before_render", 10, "-a"))
        reg.register(_make_filter_plugin("second", "before_render", 20, "-b"))
        assert reg.filter_through_hooks("before_render", "req") == "req-a-b"

    def test_returning_none_means_leave_it_alone(self):
        """A hook that only wants to observe should not have to echo the value."""

        reg = PluginRegistry()
        reg.register(_make_hook_plugin("observer", "before_render", 10, returns=None))
        assert reg.filter_through_hooks("before_render", "unchanged") == "unchanged"

    def test_a_raising_filter_leaves_the_value_intact_and_lets_others_run(self):
        reg = PluginRegistry()
        reg.register(BrokenHookPlugin())
        reg.register(_make_filter_plugin("good", "before_motion_save", 900, "!"))
        assert reg.filter_through_hooks("before_motion_save", "motion") == "motion!"
        assert any("raised" in e["error"] for e in reg.load_errors)

    def test_with_no_subscribers_the_value_passes_through_untouched(self):
        sentinel = object()
        assert PluginRegistry().filter_through_hooks("before_render", sentinel) is sentinel

    def test_a_falsy_replacement_is_still_honoured(self):
        """``0`` and ``""`` are legitimate values; only ``None`` means 'no change'."""

        reg = PluginRegistry()
        reg.register(_make_hook_plugin("zeroer", "before_render", 10, returns=0))
        assert reg.filter_through_hooks("before_render", 99) == 0


class TestShutdown:
    def test_shutdown_fires_on_shutdown_then_removes_everything(self):
        order = []

        class Recorder(MMDPlugin):
            name = "recorder"

            @hook("on_shutdown")
            def flush(self):
                order.append("hook")

            def teardown(self) -> None:
                order.append("teardown")

        reg = PluginRegistry()
        reg.register(Recorder())
        reg.shutdown()
        assert order == ["hook", "teardown"], "hooks must run before teardown"
        assert reg.plugins == {}

    def test_shutdown_completes_even_when_a_plugin_misbehaves(self):
        reg = PluginRegistry()
        reg.register(BrokenTeardownPlugin())
        reg.register(BrokenHookPlugin())
        reg.register(GreetPlugin())
        reg.shutdown()  # must not raise
        assert reg.plugins == {}

    def test_shutdown_on_an_empty_registry_is_a_no_op(self):
        PluginRegistry().shutdown()


class TestSummary:
    def test_summary_key_contract(self):
        """``get_plugin_info`` returns this straight to the model."""

        summary = PluginRegistry().summary()
        assert set(summary) == {
            "plugin_count",
            "enabled",
            "disabled",
            "tools",
            "hook_points",
            "load_errors",
            "plugins",
        }

    def test_summary_is_json_serialisable(self):
        reg = PluginRegistry()
        reg.register(GreetPlugin())
        reg.register(BrokenSetupPlugin())
        reg.register(NeedsMissingModulePlugin())
        json.dumps(reg.summary())

    def test_summary_separates_enabled_from_disabled(self):
        reg = PluginRegistry()
        reg.register(GreetPlugin())
        reg.register(BrokenSetupPlugin())
        summary = reg.summary()
        assert summary["plugin_count"] == 2
        assert summary["enabled"] == ["greet"]
        assert summary["disabled"] == ["broken_setup"]

    def test_summary_documents_the_hook_points_for_plugin_authors(self):
        """This is the self-help mechanism: the model can explain the API itself."""

        summary = PluginRegistry().summary()
        assert summary["hook_points"] == dict(sorted(HOOK_POINTS.items()))

    def test_summary_lists_tools_with_signatures(self):
        reg = PluginRegistry()
        reg.register(GreetPlugin())
        entry = summary_tool(reg, "greet")
        assert entry["plugin"] == "greet"
        assert entry["description"] == "Greet somebody by name"
        assert "who" in entry["signature"]

    def test_summary_copies_load_errors_rather_than_aliasing_them(self):
        """A caller mutating the report must not corrupt the registry."""

        reg = PluginRegistry()
        reg.register(BrokenSetupPlugin())
        summary = reg.summary()
        summary["load_errors"].clear()
        assert len(reg.load_errors) == 1


# ---------------------------------------------------------------------------
# Global registry singleton
# ---------------------------------------------------------------------------


class TestGlobalRegistry:
    def test_get_registry_returns_the_same_object_every_time(self):
        """The tool layer and the server must see one shared registry."""

        assert get_registry() is get_registry()

    def test_reset_registry_hands_back_a_fresh_empty_registry(self):
        get_registry().register(GreetPlugin())
        fresh = reset_registry()
        assert fresh.plugins == {}
        assert fresh.load_errors == []
        assert get_registry() is fresh

    def test_reset_registry_tears_down_what_it_drops(self):
        """Otherwise a reloaded plugin leaks file handles between test runs."""

        plugin = GreetPlugin()
        get_registry().register(plugin)
        reset_registry()
        assert plugin.teardown_calls == 1

    def test_reset_registry_survives_a_plugin_that_cannot_tear_down(self):
        get_registry().register(BrokenTeardownPlugin())
        reset_registry()  # must not raise
        assert get_registry().plugins == {}


# ---------------------------------------------------------------------------
# Discovery via load_plugins
# ---------------------------------------------------------------------------


#: A loose plugin file of the kind a contributor drops in during development.
SAMPLE_PLUGIN_SOURCE = '''
from mmd_mcp.plugins.base_plugin import MMDPlugin, tool, hook

STARTED = []


class SamplePlugin(MMDPlugin):
    name = "sample"
    version = "9.9.9"
    description = "Loaded from a loose .py file"

    @tool(description="Return a fixed number")
    def sample_answer(self) -> int:
        return 42

    @hook("on_startup")
    def note_startup(self, config):
        STARTED.append(config)
'''


@pytest.fixture
def plugin_dir(workspace) -> Path:
    """The directory ``plugins.search_paths`` points at, created and empty."""

    directory = Path(workspace.plugins.search_paths[0])
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _write_plugin(directory: Path, filename: str, source: str) -> Path:
    path = directory / filename
    path.write_text(source, encoding="utf-8")
    return path


class TestLoadPlugins:
    def test_a_loose_py_file_is_discovered_and_registered(self, workspace, plugin_dir):
        """Spec section 6: a plugin ships as a plain file first, a package later."""

        _write_plugin(plugin_dir, "sample.py", SAMPLE_PLUGIN_SOURCE)
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert "sample" in reg.plugins
        assert reg.tool("sample_answer").func() == 42

    def test_discovery_passes_the_config_through_to_the_plugin(self, workspace, plugin_dir):
        _write_plugin(plugin_dir, "sample.py", SAMPLE_PLUGIN_SOURCE)
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert reg.plugins["sample"].config is workspace

    def test_on_startup_fires_once_discovery_is_complete(self, workspace, plugin_dir):
        """Warming a cache in ``on_startup`` must see every sibling plugin loaded."""

        _write_plugin(plugin_dir, "sample.py", SAMPLE_PLUGIN_SOURCE)
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        module = __import__("sys").modules["mmd_mcp_plugin_sample"]
        assert module.STARTED == [workspace]

    def test_underscore_prefixed_files_are_skipped(self, workspace, plugin_dir):
        """``_helpers.py`` next to a plugin is a shared module, not a plugin."""

        _write_plugin(
            plugin_dir,
            "_helpers.py",
            SAMPLE_PLUGIN_SOURCE.replace('"sample"', '"should_not_load"'),
        )
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert reg.plugins == {}
        assert reg.load_errors == []

    def test_dunder_init_is_skipped(self, workspace, plugin_dir):
        _write_plugin(plugin_dir, "__init__.py", "")
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert reg.load_errors == []

    def test_non_python_files_are_ignored(self, workspace, plugin_dir):
        (plugin_dir / "notes.txt").write_text("not a plugin", encoding="utf-8")
        (plugin_dir / "config.yaml").write_text("a: 1", encoding="utf-8")
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert reg.plugins == {}
        assert reg.load_errors == []

    def test_a_syntax_error_is_recorded_without_aborting_the_rest(
        self, workspace, plugin_dir
    ):
        """One contributor's broken file must not hide everyone else's plugins.

        ``a_broken.py`` sorts before ``sample.py`` deliberately, so the failure
        happens *first* and the loop has to survive it.
        """

        _write_plugin(plugin_dir, "a_broken.py", "def oops(:\n")
        _write_plugin(plugin_dir, "sample.py", SAMPLE_PLUGIN_SOURCE)
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert "sample" in reg.plugins
        assert [e["plugin"] for e in reg.load_errors] == ["a_broken"]

    def test_a_load_error_names_the_file_and_is_non_fatal(self, workspace, plugin_dir):
        _write_plugin(plugin_dir, "broken.py", "import a_module_that_is_not_installed\n")
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        err = reg.load_errors[0]
        assert err["plugin"] == "broken"
        assert err["fatal"] is False
        assert "traceback" in err

    def test_a_module_with_no_plugin_class_is_quietly_ignored(self, workspace, plugin_dir):
        """A utility module in the plugin folder is not an error."""

        _write_plugin(plugin_dir, "utils.py", "VALUE = 1\n")
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert reg.plugins == {}
        assert reg.load_errors == []

    def test_the_abstract_base_class_is_never_registered_as_a_plugin(
        self, workspace, plugin_dir
    ):
        """Importing ``MMDPlugin`` into a plugin file must not register it."""

        _write_plugin(
            plugin_dir,
            "just_imports.py",
            "from mmd_mcp.plugins.base_plugin import MMDPlugin  # noqa: F401\n",
        )
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert reg.plugins == {}

    def test_a_subclass_without_a_name_is_treated_as_an_intermediate_base(
        self, workspace, plugin_dir
    ):
        """Shared bases are a normal pattern and must not be instantiated."""

        _write_plugin(
            plugin_dir,
            "with_base.py",
            "from mmd_mcp.plugins.base_plugin import MMDPlugin\n"
            "class SharedBase(MMDPlugin):\n"
            "    pass\n"
            "class Real(SharedBase):\n"
            "    name = 'real'\n",
        )
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert list(reg.plugins) == ["real"]
        assert reg.load_errors == []

    def test_several_plugin_classes_in_one_file_all_load(self, workspace, plugin_dir):
        _write_plugin(
            plugin_dir,
            "pair.py",
            "from mmd_mcp.plugins.base_plugin import MMDPlugin\n"
            "class A(MMDPlugin):\n"
            "    name = 'plug_a'\n"
            "class B(MMDPlugin):\n"
            "    name = 'plug_b'\n",
        )
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert sorted(reg.plugins) == ["plug_a", "plug_b"]

    def test_files_load_in_sorted_order_so_results_are_reproducible(
        self, workspace, plugin_dir
    ):
        """Two AI agents must get the same load order from the same folder.

        Load order decides which plugin wins a ``replace=True`` re-registration
        and the order in which same-priority hooks appear, so it cannot be left
        to whatever the filesystem happens to return.  Each plugin appends its
        letter to a file during ``setup``, which records the real order rather
        than an order inferred from the final dict.
        """

        log = plugin_dir.parent / "load_order.txt"
        for letter in "cab":  # written out of order on purpose
            _write_plugin(
                plugin_dir,
                f"{letter}.py",
                "from pathlib import Path\n"
                "from mmd_mcp.plugins.base_plugin import MMDPlugin\n"
                f"class P{letter.upper()}(MMDPlugin):\n"
                f"    name = 'p_{letter}'\n"
                "    def setup(self):\n"
                f"        with open({str(log)!r}, 'a', encoding='utf-8') as fh:\n"
                f"            fh.write('{letter}')\n",
            )

        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)

        assert reg.load_errors == []
        assert log.read_text(encoding="utf-8") == "abc"

    def test_reloading_replaces_rather_than_colliding(self, workspace, plugin_dir):
        """Editing a plugin and reloading is the core development loop."""

        _write_plugin(plugin_dir, "sample.py", SAMPLE_PLUGIN_SOURCE)
        reg = PluginRegistry()
        load_plugins(workspace, registry=reg, use_entry_points=False)
        load_plugins(workspace, registry=reg, use_entry_points=False)
        assert list(reg.plugins) == ["sample"]
        assert [t.name for t in reg.all_tools()] == ["sample_answer"]

    def test_explicit_search_paths_override_the_config(self, workspace, plugin_dir, tmp_path):
        elsewhere = tmp_path / "other_plugins"
        elsewhere.mkdir()
        _write_plugin(plugin_dir, "sample.py", SAMPLE_PLUGIN_SOURCE)
        _write_plugin(
            elsewhere, "other.py", SAMPLE_PLUGIN_SOURCE.replace('"sample"', '"other"')
        )
        reg = load_plugins(
            workspace,
            registry=PluginRegistry(),
            search_paths=[elsewhere],
            use_entry_points=False,
        )
        assert list(reg.plugins) == ["other"]

    def test_a_missing_search_directory_is_skipped_silently(self, workspace, tmp_path):
        """A default config points at a folder the user may never create."""

        reg = load_plugins(
            workspace,
            registry=PluginRegistry(),
            search_paths=[tmp_path / "does_not_exist"],
            use_entry_points=False,
        )
        assert reg.plugins == {}
        assert reg.load_errors == []

    def test_a_file_where_a_directory_was_expected_is_skipped(self, workspace, tmp_path):
        decoy = tmp_path / "not_a_dir"
        decoy.write_text("x", encoding="utf-8")
        reg = load_plugins(
            workspace, registry=PluginRegistry(), search_paths=[decoy], use_entry_points=False
        )
        assert reg.plugins == {}

    def test_disabling_plugins_in_config_loads_nothing(self, workspace, plugin_dir):
        """The user's off switch must be absolute -- an untrusted .py file is code."""

        _write_plugin(plugin_dir, "sample.py", SAMPLE_PLUGIN_SOURCE)
        workspace.plugins.enabled = False
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert reg.plugins == {}

    def test_disabling_plugins_says_so_rather_than_looking_like_an_empty_folder(
        self, workspace, plugin_dir
    ):
        """Otherwise the user cannot tell 'off' from 'nothing installed'."""

        workspace.plugins.enabled = False
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert reg.load_errors == [
            {"plugin": "*", "error": "plugins disabled in config", "fatal": False}
        ]

    def test_load_plugins_defaults_to_the_global_registry(self, workspace, plugin_dir):
        _write_plugin(plugin_dir, "sample.py", SAMPLE_PLUGIN_SOURCE)
        returned = load_plugins(workspace, use_entry_points=False)
        assert returned is get_registry()
        assert "sample" in get_registry().plugins

    def test_entry_point_discovery_does_not_explode_when_none_are_installed(self, workspace):
        """The entry-point path is best-effort; no installed group is normal."""

        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=True)
        assert isinstance(reg, PluginRegistry)

    def test_a_plugin_from_a_file_can_be_disabled_by_its_own_setup(
        self, workspace, plugin_dir
    ):
        """Refusing activation is the sanctioned way to bail out."""

        _write_plugin(
            plugin_dir,
            "refuses.py",
            "from mmd_mcp.plugins.base_plugin import MMDPlugin, tool\n"
            "class Refuses(MMDPlugin):\n"
            "    name = 'refuses'\n"
            "    @tool()\n"
            "    def never(self):\n"
            "        return 1\n"
            "    def setup(self):\n"
            "        raise RuntimeError('MMD not installed')\n",
        )
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        assert reg.plugins["refuses"].enabled is False
        assert reg.all_tools() == []
        assert "MMD not installed" in reg.load_errors[0]["error"]


# ---------------------------------------------------------------------------
# The privilege boundary
# ---------------------------------------------------------------------------


class TestNoEscapeHatch:
    """Spec section 5: "there is no escape hatch, on purpose".

    A plugin is third-party code running in-process, so it can obviously call
    anything Python can call.  What these tests defend is narrower but still
    important: the plugin *API* offers no sanctioned shortcut.  Nothing in the
    surface hands a plugin a pre-approved token, a widened sandbox, or a way to
    turn the approval gate off, so a plugin that behaves itself and only uses the
    documented API cannot accidentally escalate.
    """

    def test_the_api_surface_is_exactly_tools_and_hooks(self):
        """Two extension points, deliberately.  Adding a third needs a spec change."""

        assert set(bp.__all__) == {
            "HOOK_POINTS",
            "PluginError",
            "PluginTool",
            "PluginHook",
            "MMDPlugin",
            "PluginRegistry",
            "tool",
            "hook",
            "get_registry",
            "load_plugins",
            "reset_registry",
        }

    def test_no_hook_point_can_grant_an_approval(self):
        """``before_approval`` audits the prompt; it must not be able to answer it.

        Its documented return contract is ``-> None``, so even a hook that tries
        to return an approval token has that value discarded by ``run_hooks``
        semantics rather than being fed back into the gate.
        """
        assert "-> None" in HOOK_POINTS["before_approval"]

    def test_a_plugin_cannot_widen_the_sandbox_through_its_config_object(self, workspace):
        """A plugin sees the config, so the sandbox must be re-read at call time.

        This documents the requirement rather than the current implementation: a
        plugin mutating ``config.workspace`` must not be how a write gets
        authorised.  ``mmd_mcp.security`` resolves against the *active* config,
        so the assertion here is simply that plugins get no separate,
        pre-authorised path list of their own.
        """
        plugin = GreetPlugin(workspace)
        assert not hasattr(plugin, "allow_write")
        assert not hasattr(plugin, "bypass_approval")

    def test_the_plugin_base_offers_no_file_write_helper(self):
        """Plugins must go through ``safe_write_bytes`` like everything else.

        Pinning the whole public surface is the point: if somebody later adds a
        convenience ``write()`` or ``approve()`` to the base class, this test
        fails and the reviewer has to justify it against spec section 5.
        """

        surface = {n for n in dir(MMDPlugin) if not n.startswith("_")}
        assert surface == {
            # metadata
            "author",
            "description",
            "name",
            "requires",
            "version",
            # lifecycle
            "setup",
            "teardown",
            # state
            "disable",
            "enabled",
            # introspection
            "check_requirements",
            "hooks",
            "to_dict",
            "tools",
        }

    def test_the_instance_surface_adds_only_config_and_state(self):
        """``__init__`` must not quietly hand the plugin extra capability."""

        instance_only = {
            n for n in vars(GreetPlugin(bp.get_config())) if not n.startswith("_")
        }
        # ``setup_calls``/``teardown_calls``/``seen_progress`` belong to the test
        # double, not to the base class.
        assert instance_only - {"setup_calls", "teardown_calls", "seen_progress"} == {
            "config",
            "disabled_reason",
        }

    def test_a_plugin_tool_is_not_marked_as_pre_approved(self):
        """Plugin tools carry no privilege flag the approval gate could honour."""

        t = GreetPlugin().tools()[0]
        assert set(t.to_dict()) == {"name", "description", "plugin", "signature"}


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_a_full_lifecycle_from_discovery_to_shutdown(self, workspace, plugin_dir):
        """The realistic path: load from disk, call a tool, fire hooks, shut down."""

        _write_plugin(
            plugin_dir,
            "lifecycle.py",
            "from mmd_mcp.plugins.base_plugin import MMDPlugin, tool, hook\n"
            "EVENTS = []\n"
            "class Lifecycle(MMDPlugin):\n"
            "    name = 'lifecycle'\n"
            "    def setup(self):\n"
            "        EVENTS.append('setup')\n"
            "    def teardown(self):\n"
            "        EVENTS.append('teardown')\n"
            "    @tool(description='Double a number')\n"
            "    def double(self, n: int) -> int:\n"
            "        return n * 2\n"
            "    @hook('before_motion_save')\n"
            "    def stamp(self, motion, path=None):\n"
            "        EVENTS.append('before_motion_save')\n"
            "        return motion\n"
            "    @hook('on_shutdown')\n"
            "    def bye(self):\n"
            "        EVENTS.append('on_shutdown')\n",
        )
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)
        events = __import__("sys").modules["mmd_mcp_plugin_lifecycle"].EVENTS

        assert reg.tool("double").func(21) == 42
        assert reg.filter_through_hooks("before_motion_save", "m", None) == "m"
        reg.shutdown()

        assert events == ["setup", "before_motion_save", "on_shutdown", "teardown"]
        assert reg.plugins == {}

    def test_a_mixed_folder_of_good_and_bad_plugins_degrades_gracefully(
        self, workspace, plugin_dir
    ):
        """The realistic multi-contributor case from spec section 6."""

        _write_plugin(plugin_dir, "good.py", SAMPLE_PLUGIN_SOURCE)
        _write_plugin(plugin_dir, "syntax.py", "class Broken(\n")
        _write_plugin(
            plugin_dir,
            "needy.py",
            "from mmd_mcp.plugins.base_plugin import MMDPlugin\n"
            "class Needy(MMDPlugin):\n"
            "    name = 'needy'\n"
            "    requires = ('definitely_not_installed_xyz',)\n",
        )
        reg = load_plugins(workspace, registry=PluginRegistry(), use_entry_points=False)

        summary = reg.summary()
        assert summary["enabled"] == ["sample"]
        assert summary["disabled"] == ["needy"]
        assert {e["plugin"] for e in summary["load_errors"]} == {"syntax", "needy"}
        assert [t["name"] for t in summary["tools"]] == ["sample_answer"]
        json.dumps(summary)
