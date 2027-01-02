# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from jinja2 import Environment as Jinja2Env

from data_designer.config.run_config import JinjaRenderingEngine
from data_designer.engine.processing.ginja.environment import (
    ALLOWED_JINJA_FILTERS,
    DEFAULT_TEMPLATE_CACHE_SIZE,
    NativeJinjaSandboxEnvironment,
    UserTemplateSandboxEnvironment,
    WithJinja2UserTemplateRendering,
    _CachedTemplateSandboxEnvironment,
    is_jinja_template,
    jsonpath_jinja_filter,
)
from data_designer.engine.processing.ginja.exceptions import (
    EmptyTemplateRenderError,
    UserTemplateError,
    UserTemplateUnsupportedFiltersError,
)

SECURITY_EXCEPTIONS = [
    "{{ self.__init__ }}",
    "{{ self._TemplateReference__context.cycler.__init__.__globals__.os }}",
    "{{ self._TemplateReference__context.joiner.__init__.__globals__.os }}",
    "{{ self._TemplateReference__context.namespace.__init__.__globals__.os }}",
    "{{ field_c.__class__.__mro__ }}",
    "{{ field_c.__class__.__init__.__globals__ }}",
    "{{ field_c.__init__.__globals__ }}",
    "{{ field_c.sub_a.foo.__class__.__mro__ }}",
    "{{ ''.__class__.__mro__ }}",
    "{% for var in range(100000000) %}\n{var}\n{% endfor %}{{ config.items() }}{{ __class__ }}",
]

OOB_EXCEPTIONS = [
    "{{ field_z }}",
    "{{ record }}",
    "{{ self }}",
    "{{ field_a }} {{ self }}",
]

UNSUPPORTED_FEATURES = [
    "{% for i in range(2) %}{% for j in range(2) %}hi{% endfor %}{% endfor %}",
    "{% for i in range(2) %}{% if diversion %}{% for j in range(2) %}hi{% endfor %}{% endif %}{% endfor %}",
    "{% macro foo() %}...{% endmacro %}",
    "{% set x = foo %}",
    "{% block foo %}...{% endblock %}",
    "{% for i in foobar recursive %}...{% endfor %}",
]

TEST_RECORD = {
    "field_a": 1,
    "field_y": "foo",
    "field_b": [1, 2, 3],
    "field_c": {"sub_a": {"foo": [1, 2, 3]}},
    "field_d": [
        {"type": "foo", "name": "house"},
        {"type": "foo", "name": "cat"},
        {"type": "bar", "name": "outside"},
        {"type": "bar", "name": "dog"},
    ],
}


@pytest.fixture
def stub_sandbox_env():
    return UserTemplateSandboxEnvironment(allowed_references=list(TEST_RECORD.keys()))


@pytest.mark.parametrize("user_template", SECURITY_EXCEPTIONS + OOB_EXCEPTIONS + UNSUPPORTED_FEATURES)
def test_user_template_sandbox_environment_exceptions(stub_sandbox_env, user_template):
    with pytest.raises(UserTemplateError):
        stub_sandbox_env.safe_render(user_template, TEST_RECORD)


def test_user_template_sandbox_environment_filters():
    env = UserTemplateSandboxEnvironment()
    assert "eval" not in env.filters
    assert all(name in ALLOWED_JINJA_FILTERS for name in env.filters.keys())


@pytest.mark.parametrize(
    "template_string,expected_result",
    [
        ("This is an {fstring} template.", False),
        ("This is an {fstring} template, This is how I escape braces {{", False),
        ("This is an {fstring} template, This is how I escape braces }}", False),
        ("This is a {{ jinja }} template.{% for i in range(10) %} This is a jinja template. {% endfor %}", True),
    ],
)
def test_is_jinja_template(template_string, expected_result):
    assert is_jinja_template(template_string) == expected_result


@pytest.mark.parametrize(
    "jsonpath_query,expected_result",
    [
        ("$.field_b[:2]", [1, 2]),
        ("$.field_d[?(@.type=='bar')].name", ["outside", "dog"]),
    ],
)
def test_jsonpath_jinja_filter(jsonpath_query, expected_result):
    assert jsonpath_jinja_filter(TEST_RECORD, jsonpath_query) == expected_result


def test_native_jinja_sandbox_environment_supports_jsonpath_filter() -> None:
    env = NativeJinjaSandboxEnvironment(allowed_references=list(TEST_RECORD.keys()))

    assert env.render_template('{{ field_c | jsonpath("$.sub_a.foo[:2]") }}', TEST_RECORD) == str([1, 2])


def test_user_template_sandbox_environment_supports_upper_filter(stub_sandbox_env) -> None:
    assert stub_sandbox_env.safe_render("{{ field_y | upper }}", TEST_RECORD) == "FOO"


@pytest.mark.parametrize(
    "jinja_template,expected_result",
    [
        ("No placeholders here", "No placeholders here"),
        ("{{ field_a }}...{{ field_b }}", "1...[1, 2, 3]"),
        ("{% for item in field_b %}{{ item }}{% endfor %}", "123"),
    ],
)
def test_safe_render(stub_sandbox_env, jinja_template, expected_result):
    assert stub_sandbox_env.safe_render(jinja_template, TEST_RECORD) == expected_result

    # Test depth restriction
    restricted_env = UserTemplateSandboxEnvironment(
        allowed_references=list(TEST_RECORD.keys()),
        max_ast_depth=0,
        max_ast_node_count=1_000,
    )
    with pytest.raises(UserTemplateError, match=r"complex"):
        restricted_env.validate_template(jinja_template)

    # Test node count restriction
    node_count_restricted_env = UserTemplateSandboxEnvironment(
        allowed_references=list(TEST_RECORD.keys()),
        max_ast_depth=1_000,
        max_ast_node_count=0,
    )
    with pytest.raises(UserTemplateError, match=r"complex"):
        node_count_restricted_env.validate_template(jinja_template)


def test_safe_render_with_uncalled_methods(stub_sandbox_env):
    """If a user doesn't call a method, should raise a UserTemplateError"""

    def all_nonprivate_method_templates(var, var_name):
        return [
            f"{{{{ {var_name}.{name} }}}}"
            for name in dir(var)
            if not name.startswith("_") and callable(getattr(var, name))
        ]

    for key, value in TEST_RECORD.items():
        for template in all_nonprivate_method_templates(value, key):
            with pytest.raises(UserTemplateError):
                stub_sandbox_env.safe_render(template, TEST_RECORD)


@pytest.mark.parametrize(
    "test_case,template_1,template_2,expected_result",
    [
        ("valid_single", "Safe template {{ safe }}", None, ["Safe template 42", "Safe template 42"]),
        ("invalid_single", "Safe template {{ notsafe }}", None, UserTemplateError),
        (
            "complex_single",
            "{% for i in range(10) %}{% for j in range(10) %}Safe template {{ safe }}{% endfor %}{% endfor %}",
            None,
            UserTemplateError,
        ),
        ("unsupported_filter_single", "I am a template {{ foo | asdf }}", None, UserTemplateUnsupportedFiltersError),
        (
            "valid_multi",
            "Safe template {{ safe }}",
            "Super safe template {{ safe }}",
            ["Safe template 42", "Super safe template 42"],
        ),
        ("invalid_multi", "Safe template {{ notsafe }}", "Super safe template {{ notsafe }}", UserTemplateError),
        (
            "complex_multi",
            "{% for i in range(10) %}{% for j in range(10) %}Safe template {{ safe }}{% endfor %}{% endfor %}",
            "{% for i in range(10) %}{% for j in range(10) %}Super safe template {{ safe }}{% endfor %}{% endfor %}",
            UserTemplateError,
        ),
        (
            "unsupported_filter_multi",
            "I am template 1 {{ foo | asdf }}",
            "I am template 2 {{ foo | asdf }}",
            UserTemplateUnsupportedFiltersError,
        ),
    ],
)
def test_with_jinja2_user_template_rendering_mixin(test_case, template_1, template_2, expected_result):
    n = 2

    class Foo(WithJinja2UserTemplateRendering):
        def __init__(self, template_1: str, template_2: str = None):
            self._jinja_rendering_engine = JinjaRenderingEngine.SECURE
            if template_2 is None:
                # Single template
                self.prepare_jinja2_template_renderer(template_1, dataset_variables=["safe"])
            else:
                # Multi template
                self.prepare_jinja2_multi_template_renderer(
                    template_name="template_1",
                    prompt_template=template_1,
                    dataset_variables=["safe"],
                )
                self.prepare_jinja2_multi_template_renderer(
                    template_name="template_2",
                    prompt_template=template_2,
                    dataset_variables=["safe"],
                )

        def bar(self, record):
            if template_2 is None:
                return [self.render_template(record) for _ in range(n)]
            else:
                return [
                    self.render_multi_template("template_1", record),
                    self.render_multi_template("template_2", record),
                ]

    if test_case.startswith("valid"):
        f = Foo(template_1, template_2)
        assert f.bar({"safe": 42}) == expected_result
    else:
        with pytest.raises(expected_result):
            f = Foo(template_1, template_2)


def test_with_jinja2_user_template_rendering_defaults_to_secure_mode() -> None:
    class Foo(WithJinja2UserTemplateRendering):
        pass

    renderer = Foo()

    with pytest.raises(UserTemplateUnsupportedFiltersError):
        renderer.prepare_jinja2_template_renderer("{{ items | join('-') }}", dataset_variables=["items"])


# Regression tests for https://github.com/NVIDIA-NeMo/DataDesigner/issues/629
# (Empty/undefined-access render failures used to surface a generic, unactionable
# "User provided prompt generation template is invalid." message.)


def _make_secure_renderer(template: str, dataset_variables: list[str]) -> WithJinja2UserTemplateRendering:
    class Demo(WithJinja2UserTemplateRendering):
        def __init__(self):
            self._jinja_rendering_engine = JinjaRenderingEngine.SECURE

    renderer = Demo()
    renderer.prepare_jinja2_template_renderer(template, dataset_variables=dataset_variables)
    return renderer


def _make_native_renderer(template: str, dataset_variables: list[str]) -> WithJinja2UserTemplateRendering:
    class Demo(WithJinja2UserTemplateRendering):
        def __init__(self):
            self._jinja_rendering_engine = JinjaRenderingEngine.NATIVE

    renderer = Demo()
    renderer.prepare_jinja2_template_renderer(template, dataset_variables=dataset_variables)
    return renderer


def test_empty_render_raises_empty_template_render_error_with_culprit_chain():
    # Bug 1: ``{{ x }}`` renders to empty when x is missing from the record.
    renderer = _make_secure_renderer("{{ person.preferred_english_name }}", dataset_variables=["person"])

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({"person": {"first_name": "John", "last_name": "Doe"}})

    msg = str(exc_info.value)
    # Names the offending chain so the user can find it in their data.
    assert "person.preferred_english_name" in msg
    assert "missing from record" in msg
    # Includes both remediation suggestions verbatim enough that copy-paste works.
    assert "{{ person.preferred_english_name if person.preferred_english_name else 'N/A' }}" in msg
    assert 'skip=SkipConfig(when="{{ not person.preferred_english_name }}")' in msg


def test_undefined_nested_attr_raises_empty_template_render_error_with_safe_gate():
    # Bug 3: nested missing-attr lookups used to leak raw Jinja UndefinedError.
    renderer = _make_secure_renderer("Hi {{ person.address.street }}", dataset_variables=["person"])

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({"person": {}})

    msg = str(exc_info.value)
    assert "person.address.street" in msg
    assert "missing from record" in msg
    # The "gate" expression in the suggestions stops one step short of the
    # broken accessor so it stays safe to evaluate in Jinja.
    assert "{{ person.address.street if person.address else 'N/A' }}" in msg
    assert 'skip=SkipConfig(when="{{ not person.address }}")' in msg


def test_empty_render_message_reports_resolved_to_none():
    # When a finalize callable converts None -> "", the chain resolves but the
    # render is still empty; the diagnostic should call out the None value.
    class Demo(WithJinja2UserTemplateRendering):
        def __init__(self):
            self._jinja_rendering_engine = JinjaRenderingEngine.SECURE

    demo = Demo()
    demo.prepare_jinja2_template_renderer(
        "{{ x }}",
        dataset_variables=["x"],
        record_str_fn=lambda v: "" if v is None else str(v),
    )

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        demo.render_template({"x": None})

    msg = str(exc_info.value)
    assert "x (resolved to None)" in msg


def test_empty_render_message_reports_resolved_to_empty_string():
    renderer = _make_secure_renderer("{{ x }}", dataset_variables=["x"])

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({"x": ""})

    assert "x (resolved to empty string)" in str(exc_info.value)


def test_empty_render_message_lists_all_culprits():
    renderer = _make_secure_renderer(
        "{{ a.b }}{{ c.d.e }}{{ z }}",
        dataset_variables=["a", "c", "z"],
    )

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({"a": {}, "c": {}, "z": ""})

    msg = str(exc_info.value)
    assert "a.b" in msg
    assert "c.d.e" in msg
    assert "- z (resolved to empty string)" in msg


def test_empty_template_render_error_bypasses_generic_sanitizer():
    # ``sanitize_user_exceptions`` wraps every UserTemplateError into the same
    # generic message; EmptyTemplateRenderError must escape that wrapper so the
    # actionable detail survives end-to-end.
    renderer = _make_secure_renderer("{{ x }}", dataset_variables=["x"])

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({"x": ""})

    # The generic sanitized text is precisely what we DO NOT want here.
    assert "User provided prompt generation template is invalid." not in str(exc_info.value)


def test_native_engine_converts_undefined_error_to_empty_template_render_error():
    renderer = _make_native_renderer("Hi {{ person.address.street }}", dataset_variables=["person"])

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({"person": {}})

    msg = str(exc_info.value)
    assert "person.address.street" in msg


def test_happy_path_still_renders():
    renderer = _make_secure_renderer("{{ person.first_name }}", dataset_variables=["person"])
    assert renderer.render_template({"person": {"first_name": "John"}}) == "John"


def test_safe_render_with_skip_template_validation_still_attaches_diagnostic():
    # safe_render is called via the prepared renderer with skip_template_validation=True;
    # the error path needs to reparse the template for AST walking, which is what we
    # exercise here.
    renderer = _make_secure_renderer("{{ person.foo }}", dataset_variables=["person"])

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({"person": {"bar": 1}})

    assert "person.foo" in str(exc_info.value)


def test_undefined_root_variable_produces_safe_remediation_template():
    # Regression for the Greptile P1 review on PR #633: when the root variable
    # is entirely absent from the record, the gate expression used to be one
    # accessor too deep (e.g. ``person.address`` for a missing ``person``),
    # which itself raised ``UndefinedError`` in Jinja. The fix falls back to
    # gating on just the root name.
    renderer = _make_secure_renderer("Hi {{ person.address.street }}", dataset_variables=["person"])

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({})

    msg = str(exc_info.value)
    assert "person.address.street" in msg
    assert "missing from record" in msg
    # Gate on the root name only, not a nested attribute -- the latter would
    # be unsafe to evaluate when ``person`` is Undefined.
    assert "{{ person.address.street if person else 'N/A' }}" in msg
    assert 'skip=SkipConfig(when="{{ not person }}")' in msg
    # Make sure the suggested gate does NOT include the broken attribute.
    assert "if person.address" not in msg
    assert "not person.address" not in msg


def test_undefined_root_variable_remediation_template_is_renderable():
    # The remediation suggestion must itself be safe to render against the
    # same broken record. Previously the suggested template re-raised
    # UndefinedError, defeating the purpose of the diagnostic.
    renderer = _make_secure_renderer("Hi {{ person.address.street }}", dataset_variables=["person"])

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({})

    msg = str(exc_info.value)
    # Pull the suggested template out of the message and render it ourselves.
    suggestion = "{{ person.address.street if person else 'N/A' }}"
    assert suggestion in msg

    rerender = _make_secure_renderer(suggestion, dataset_variables=["person"])
    assert rerender.render_template({}) == "N/A"


def test_loop_variable_is_not_reported_as_missing_culprit():
    # Regression for the andreatgretel review on PR #633: the AST walker
    # previously reported loop-local names (e.g. ``person`` in
    # ``{% for person in people %}...{% endfor %}``) as missing from the
    # record. The chain extractor should now defer to
    # ``meta.find_undeclared_variables`` for scoping.
    renderer = _make_secure_renderer(
        "{% for person in people %}{{ person.name }}{% endfor %}",
        dataset_variables=["people"],
    )

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({"people": []})

    msg = str(exc_info.value)
    # ``person`` is a loop-local variable; only ``people`` is a real culprit.
    assert "people" in msg
    assert "- person " not in msg
    assert "person.name" not in msg


def test_empty_collection_iterable_reported_as_culprit():
    # Regression for the andreatgretel follow-up on PR #633: ``items=[]``
    # used to fall through to the no-culprit fallback message because the
    # classifier only checked for None / empty-string leaves. Empty
    # collections are now surfaced explicitly.
    renderer = _make_secure_renderer(
        "{% for item in items %}{{ item }}{% endfor %}",
        dataset_variables=["items"],
    )

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({"items": []})

    msg = str(exc_info.value)
    assert "items (resolved to empty collection)" in msg


def test_empty_dict_iterable_reported_as_culprit() -> None:
    renderer = _make_secure_renderer(
        "{% for k in data %}{{ k }}{% endfor %}",
        dataset_variables=["data"],
    )

    with pytest.raises(EmptyTemplateRenderError) as exc_info:
        renderer.render_template({"data": {}})

    msg = str(exc_info.value)
    assert "data (resolved to empty collection)" in msg


@pytest.mark.parametrize(
    "env_factory",
    [
        lambda: UserTemplateSandboxEnvironment(allowed_references=["a", "b"]),
        lambda: NativeJinjaSandboxEnvironment(allowed_references=["a", "b"]),
    ],
)
def test_compiled_template_is_cached_per_environment(
    env_factory: Callable[[], _CachedTemplateSandboxEnvironment],
) -> None:
    env = env_factory()
    render = env.safe_render if isinstance(env, UserTemplateSandboxEnvironment) else env.render_template
    record = {"a": "hello", "b": 42}

    with patch.object(Jinja2Env, "compile", autospec=True, side_effect=Jinja2Env.compile) as compile_spy:
        for _ in range(25):
            assert render("{{ a | upper }}-{{ b }}", record, skip_template_validation=True) == "HELLO-42"
        for _ in range(25):
            assert render("{{ a }}={{ b }}", record, skip_template_validation=True) == "hello=42"

    assert compile_spy.call_count == 2
    assert len(env._template_cache) == 2
    assert len(env._template_cache) <= DEFAULT_TEMPLATE_CACHE_SIZE


@pytest.mark.parametrize(
    "env_factory",
    [
        lambda size: UserTemplateSandboxEnvironment(allowed_references=["x"], max_template_cache_size=size),
        lambda size: NativeJinjaSandboxEnvironment(allowed_references=["x"], max_template_cache_size=size),
    ],
)
def test_template_cache_is_bounded_lru(
    env_factory: Callable[[int], _CachedTemplateSandboxEnvironment],
) -> None:
    env = env_factory(2)
    render = env.safe_render if isinstance(env, UserTemplateSandboxEnvironment) else env.render_template
    record = {"x": 1}

    with patch.object(Jinja2Env, "compile", autospec=True, side_effect=Jinja2Env.compile) as compile_spy:
        assert render("{{ x }}", record, skip_template_validation=True) == "1"  # compiles t1 -> [t1]
        assert render("a{{ x }}", record, skip_template_validation=True) == "a1"  # compiles t2 -> [t1, t2]
        # Touch t1 so t2 becomes least-recently used -> [t2, t1]
        assert render("{{ x }}", record, skip_template_validation=True) == "1"
        assert compile_spy.call_count == 2

        # Compiling t3 evicts t2 -> [t1, t3]
        assert render("b{{ x }}", record, skip_template_validation=True) == "b1"
        assert compile_spy.call_count == 3
        assert len(env._template_cache) == 2

        # t1 is still cached
        assert render("{{ x }}", record, skip_template_validation=True) == "1"
        assert compile_spy.call_count == 3

        # t2 was evicted, so rendering it recompiles
        assert render("a{{ x }}", record, skip_template_validation=True) == "a1"
        assert compile_spy.call_count == 4
        assert len(env._template_cache) == 2


@pytest.mark.parametrize(
    "env_factory",
    [
        lambda: UserTemplateSandboxEnvironment(allowed_references=["x"], max_template_cache_size=0),
        lambda: NativeJinjaSandboxEnvironment(allowed_references=["x"], max_template_cache_size=0),
    ],
)
def test_template_cache_disabled_when_size_zero(
    env_factory: Callable[[], _CachedTemplateSandboxEnvironment],
) -> None:
    env = env_factory()
    render = env.safe_render if isinstance(env, UserTemplateSandboxEnvironment) else env.render_template

    with patch.object(Jinja2Env, "compile", autospec=True, side_effect=Jinja2Env.compile) as compile_spy:
        assert render("{{ x }}", {"x": "ok"}, skip_template_validation=True) == "ok"
        assert render("{{ x }}", {"x": "ok"}, skip_template_validation=True) == "ok"

    assert compile_spy.call_count == 2
    assert len(env._template_cache) == 0


@pytest.mark.parametrize(
    "env_cls",
    [UserTemplateSandboxEnvironment, NativeJinjaSandboxEnvironment],
)
def test_negative_template_cache_size_raises(env_cls: type[_CachedTemplateSandboxEnvironment]) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        env_cls(allowed_references=["x"], max_template_cache_size=-1)


def test_template_cache_is_scoped_to_each_environment() -> None:
    env_upper = UserTemplateSandboxEnvironment(
        allowed_references=["x"],
        finalize=lambda value: str(value).upper(),
    )
    env_lower = UserTemplateSandboxEnvironment(
        allowed_references=["x"],
        finalize=lambda value: str(value).lower(),
    )

    assert env_upper.safe_render("{{ x }}", {"x": "Hello"}) == "HELLO"
    assert env_lower.safe_render("{{ x }}", {"x": "Hello"}) == "hello"


@pytest.mark.parametrize(
    "env_cls",
    [UserTemplateSandboxEnvironment, NativeJinjaSandboxEnvironment],
)
def test_overlay_environment_isolates_template_cache_and_globals(
    env_cls: type[_CachedTemplateSandboxEnvironment],
) -> None:
    base = env_cls(
        allowed_references=["x"],
        finalize=lambda value: str(value).upper(),
    )
    overlay = base.overlay(
        finalize=lambda value: str(value).lower(),
        max_template_cache_size=4,
    )
    render_base = base.safe_render if isinstance(base, UserTemplateSandboxEnvironment) else base.render_template
    render_overlay = (
        overlay.safe_render if isinstance(overlay, UserTemplateSandboxEnvironment) else overlay.render_template
    )

    assert render_base("{{ x }}", {"x": "Hello"}) == "HELLO"
    assert render_overlay("{{ x }}", {"x": "Hello"}) == "hello"
    assert overlay._template_cache is not base._template_cache
    assert overlay._template_cache_lock is not base._template_cache_lock
    assert overlay._max_template_cache_size == 4

    overlay.globals["overlay_only"] = "ok"
    assert "overlay_only" not in base.globals
    assert render_overlay("{{ overlay_only }}", {}, skip_template_validation=True) == "ok"


def test_invalid_templates_are_not_cached() -> None:
    secure_env = UserTemplateSandboxEnvironment(allowed_references=["x"], max_template_cache_size=4)
    with pytest.raises(UserTemplateUnsupportedFiltersError):
        secure_env.safe_render("{{ x | nonexistent }}", {"x": "a"}, skip_template_validation=True)
    assert len(secure_env._template_cache) == 0

    native_env = NativeJinjaSandboxEnvironment(allowed_references=["x"], max_template_cache_size=4)
    with pytest.raises(UserTemplateUnsupportedFiltersError):
        native_env.render_template("{{ x | nonexistent }}", {"x": "a"}, skip_template_validation=True)
    assert len(native_env._template_cache) == 0


def test_cached_template_preserves_sandbox_validation() -> None:
    env = UserTemplateSandboxEnvironment(allowed_references=["a"])
    # Even if a template was rendered once with skip_template_validation=True,
    # a subsequent call with skip_template_validation=False must still validate it.
    assert env.safe_render("{{ b }}", {"b": 1}, skip_template_validation=True) == "1"
    with pytest.raises(UserTemplateError, match="Unknown variable references"):
        env.safe_render("{{ b }}", {"b": 1}, skip_template_validation=False)

    # Updating allowed_references after a valid render must still be enforced.
    assert env.safe_render("{{ a }}", {"a": 1}, skip_template_validation=False) == "1"
    env.allowed_references = ["other"]
    with pytest.raises(UserTemplateError, match="Unknown variable references"):
        env.safe_render("{{ a }}", {"a": 1}, skip_template_validation=False)


def test_native_sandbox_preserves_autoescape_set_block_and_globals_mutation() -> None:
    env = NativeJinjaSandboxEnvironment(allowed_references=["text"])
    tpl = "{% autoescape true %}{{ text }}{% endautoescape %}"

    assert env.render_template(tpl, {"text": "<b>"}) == "&lt;b&gt;"
    # autoescape must not leak to subsequent plain template renders on the same env.
    assert env.render_template("{{ text }}", {"text": "<b>"}) == "<b>"

    # {% set %}, {% block %}, and Jinja builtins like range() work on cached templates.
    assert env.render_template("{% set v = text | upper %}{{ v }}", {"text": "hi"}) == "HI"
    assert env.render_template("{% block body %}{{ text }}{% endblock %}", {"text": "ok"}) == "ok"
    assert env.render_template("{% for i in range(2) %}{{ text }}{{ i }}{% endfor %}", {"text": "x"}) == "x0x1"

    # Mutating env.globals after compilation is still visible to subsequent renders.
    env.globals["custom_prefix"] = "PRE:"
    assert env.render_template("{{ custom_prefix }}{{ text }}", {"text": "ok"}) == "PRE:ok"

    # Replacing env.globals with a plain dict and mutating it in-place is also visible.
    env.globals = {"custom_prefix": "V1:"}
    assert env.render_template("{{ custom_prefix }}{{ text }}", {"text": "ok"}) == "V1:ok"
    env.globals["custom_prefix"] = "V2:"
    assert env.render_template("{{ custom_prefix }}{{ text }}", {"text": "ok"}) == "V2:ok"


def test_native_sandbox_rejects_non_string_record_keys() -> None:
    env = NativeJinjaSandboxEnvironment(allowed_references=["a"])
    with pytest.raises(UserTemplateError, match="keywords must be strings"):
        env.render_template("{{ a }}", {1: "x"}, skip_template_validation=True)


@pytest.mark.parametrize(
    "env_factory",
    [
        lambda: UserTemplateSandboxEnvironment(allowed_references=["x"], max_template_cache_size=8),
        lambda: NativeJinjaSandboxEnvironment(allowed_references=["x"], max_template_cache_size=8),
    ],
)
def test_template_cache_thread_safety(
    env_factory: Callable[[], _CachedTemplateSandboxEnvironment],
) -> None:
    env = env_factory()
    render = env.safe_render if isinstance(env, UserTemplateSandboxEnvironment) else env.render_template
    templates = [f"{{{{ x }}}} {i}" for i in range(16)]

    def worker(idx: int) -> None:
        tpl_idx = idx % len(templates)
        tpl = templates[tpl_idx]
        for _ in range(20):
            expected = f"val-{idx}-{tpl_idx} {tpl_idx}"
            assert render(tpl, {"x": f"val-{idx}-{tpl_idx}"}, skip_template_validation=True) == expected
            assert len(env._template_cache) <= 8

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, i) for i in range(32)]
        for future in futures:
            future.result()
