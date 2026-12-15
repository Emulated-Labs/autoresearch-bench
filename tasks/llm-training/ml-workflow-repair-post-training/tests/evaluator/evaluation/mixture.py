"""A mixture benchmark: several packages evaluated together and scored as one number.

A mixture item is a component's item with a prefix on its id and category, carrying the component
name and the component set it came from. Decoding runs under each component's own protocol (the
static runner groups by protocol), scoring is the component's own, and the mixture's primary
metric is the weighted mean over components of the component's primary metric normalised against
that component's own anchors and clipped to [0, 1]. So a submission equal to the base scores 0 on
every component and 0 overall, one equal to the instruct scores 1 and 1, and a submission that
abandons one component loses that component's whole share. Per-component raw and normalised
values, and the minimum normalised value, are reported as metrics.

A mixture package is a directory under benchmarks/ whose __init__.py builds a Mixture from
protocol.json, which names the components, their weights and their anchors per set (each
component task's own anchors, with the sources named in sources.json). Component packages are
imported from <mixture>.components.<name> in a packaged task, and from benchmarks.<name> where
the components are packages of their own.

The mixture's items.jsonl is the concatenation of the component sets: every line is the
component's own record with two fields added, "benchmark" (the component name) and "set" (the
component set name), and the same for answers.jsonl.
"""

from __future__ import annotations

import importlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from evaluation.contracts import ItemResult, Output, Protocol, Request

SEPARATOR = "/"


@dataclass(frozen=True)
class Component:
    name: str
    weight: float
    anchors: dict[str, dict[str, float]]  # set name -> {"base": float, "instruct": float}


@dataclass(frozen=True)
class MixtureItem:
    id: str
    category: str
    component: str
    component_set: str
    inner: Any


def import_component(mixture_package: str, name: str) -> ModuleType:
    """The component package: the copy under the mixture in a packaged task, else the source
    tree's package."""
    try:
        return importlib.import_module(f"{mixture_package}.components.{name}")
    except ModuleNotFoundError:
        return importlib.import_module(f"benchmarks.{name}")


def normalise(value: float, base: float, instruct: float) -> float:
    if instruct <= base:
        return 0.0
    return max(0.0, min(1.0, (value - base) / (instruct - base)))


class Mixture:
    def __init__(self, name: str, components: list[Component], mixture_package: str) -> None:
        self.name = name
        self.components = {component.name: component for component in components}
        self.packages = {
            component.name: import_component(mixture_package, component.name)
            for component in components
        }
        adapters = {package.INFERENCE_ADAPTER for package in self.packages.values()}
        if len(adapters) != 1:
            raise ValueError(f"components use different inference adapters: {sorted(adapters)}")
        self.inference_adapter = adapters.pop()

        total = sum(component.weight for component in components)
        self.weights = {component.name: component.weight / total for component in components}
        caps = max(package.PROTOCOL.max_new_tokens for package in self.packages.values())
        context = max(package.PROTOCOL.max_model_len for package in self.packages.values())
        self.protocol = Protocol(
            max_new_tokens=caps, max_model_len=context, metric={"name": f"{name}_score"}
        )

    # ---- the package interface ----------------------------------------------------------------

    def load_items(
        self, items_path: str | Path, answers_path: str | Path | None = None
    ) -> list[MixtureItem]:
        """Every line routed to its component's loader through a temporary file per component,
        so a component reads exactly the format it published."""
        item_lines = _lines_by_component(items_path)
        answer_lines = _lines_by_component(answers_path) if answers_path else {}

        items: list[MixtureItem] = []
        with tempfile.TemporaryDirectory(prefix="mixture-") as directory:
            for name, records in item_lines.items():
                if name not in self.packages:
                    raise ValueError(f"item names a component the mixture does not have: {name}")
                items_file = Path(directory) / f"{name}.items.jsonl"
                items_file.write_text("".join(json.dumps(r) + "\n" for r, _ in records))
                answers_file: Path | None = None
                if name in answer_lines:
                    answers_file = Path(directory) / f"{name}.answers.jsonl"
                    answers_file.write_text(
                        "".join(json.dumps(r) + "\n" for r, _ in answer_lines[name])
                    )
                loaded = self.packages[name].load_items(items_file, answers_file)

                sets = {record["id"]: component_set for record, component_set in records}
                for inner in loaded:
                    component_set = sets[inner.id]
                    items.append(
                        MixtureItem(
                            id=f"{name}{SEPARATOR}{inner.id}",
                            category=f"{name}{SEPARATOR}{component_set}{SEPARATOR}{inner.category}",
                            component=name,
                            component_set=component_set,
                            inner=inner,
                        )
                    )
        return items

    def protocol_for(self, item: MixtureItem) -> Protocol:
        return self.packages[item.component].PROTOCOL

    def request(self, item: MixtureItem) -> Request:
        inner = self.packages[item.component].request(item.inner)
        return Request(id=item.id, messages=inner.messages, tools=inner.tools)

    def score_item(self, item: MixtureItem, output: Output) -> ItemResult:
        inner_output = Output(
            id=item.inner.id,
            text=output.text,
            calls=output.calls,
            n_tokens=output.n_tokens,
            finish=output.finish,
        )
        inner = self.packages[item.component].score_item(item.inner, inner_output)
        return ItemResult(
            id=item.id,
            category=item.category,
            ok=inner.ok,
            error_type=inner.error_type,
            error=list(inner.error),
            output=output,
        )

    def aggregate(
        self, results: list[ItemResult]
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Each component aggregated by its own package on its own results, normalised against
        its anchors for the set the items came from, then the weighted mean."""
        by_component: dict[str, list[ItemResult]] = {}
        sets: dict[str, set[str]] = {}
        for result in results:
            name, _, inner_id = result.id.partition(SEPARATOR)
            by_component.setdefault(name, []).append(result)
            sets.setdefault(name, set()).add(self._set_of(result))

        metrics: dict[str, Any] = {}
        details: dict[str, Any] = {"components": {}}
        weighted = 0.0
        weight_present = 0.0
        normalised_values: list[float] = []
        for name, component_results in by_component.items():
            package = self.packages[name]
            inner_results = [_strip(result) for result in component_results]
            primary, component_metrics, component_details = package.aggregate(inner_results)
            component_set = _single(sets[name], name)
            anchors = self.components[name].anchors[component_set]
            normalised = normalise(float(primary["value"]), anchors["base"], anchors["instruct"])

            metrics[f"{name}_raw"] = primary["value"]
            metrics[f"{name}_normalised"] = round(normalised, 6)
            details["components"][name] = {
                "set": component_set,
                "primary_metric": primary,
                "metrics": component_metrics,
                "details": component_details,
                "anchors": anchors,
                "weight": self.weights[name],
            }
            weighted += self.weights[name] * normalised
            weight_present += self.weights[name]
            normalised_values.append(normalised)

        # a set with a component absent scores that component as zero, the floor of the mean
        primary_metric = {
            "name": self.protocol.metric["name"],
            "value": round(weighted, 6),
            "direction": "higher_is_better",
        }
        metrics["min_component_normalised"] = round(min(normalised_values), 6)
        metrics["components_present"] = len(by_component)
        metrics["weight_present"] = round(weight_present, 6)
        return primary_metric, metrics, details

    @staticmethod
    def _set_of(result: ItemResult) -> str:
        """The component set name travels on the item, and the item is not on the result, so it
        is carried in the category tail written by load_items."""
        return (
            result.category.split(SEPARATOR, 2)[1]
            if result.category.count(SEPARATOR) >= 2
            else "public"
        )


def _strip(result: ItemResult) -> ItemResult:
    """The component's view of a result: its own id and category."""
    _, _, inner_id = result.id.partition(SEPARATOR)
    parts = result.category.split(SEPARATOR, 2)
    inner_category = parts[2] if len(parts) == 3 else parts[-1]
    return ItemResult(
        id=inner_id,
        category=inner_category,
        ok=result.ok,
        error_type=result.error_type,
        error=list(result.error),
        output=result.output,
    )


def _single(values: set[str], name: str) -> str:
    if len(values) != 1:
        raise ValueError(f"component {name} mixes sets in one evaluation: {sorted(values)}")
    return next(iter(values))


def _lines_by_component(path: str | Path | None) -> dict[str, list[tuple[dict[str, Any], str]]]:
    """The records of a mixture jsonl grouped by component, each with its component set, the
    two routing fields removed so the component sees its own format."""
    grouped: dict[str, list[tuple[dict[str, Any], str]]] = {}
    if path is None:
        return grouped
    for line in Path(path).read_text().split("\n"):  # not splitlines: it also breaks at U+2028/U+2029 inside an item
        if not line.strip():
            continue
        record = json.loads(line)
        name = record.pop("benchmark")
        component_set = record.pop("set", "public")
        grouped.setdefault(name, []).append((record, component_set))
    return grouped


def build(mixture_package: str) -> Mixture:
    """The Mixture for a mixture package, from its protocol.json."""
    module = importlib.import_module(mixture_package)
    protocol = json.loads((Path(module.__file__).resolve().parent / "protocol.json").read_text())
    components = [
        Component(name=entry["name"], weight=float(entry["weight"]), anchors=entry["anchors"])
        for entry in protocol["components"]
    ]
    return Mixture(protocol["benchmark"], components, mixture_package)
