"""Build the curated API documentation and guides for GitHub Pages.

Run from the repository root: ``python -m confoundry.documentation --output site``.
Only the explicitly listed public modules and tracked guides are published;
local data, generated reports, credentials and unrelated drafts are never copied.
"""

import argparse
import importlib
from html import escape
from pathlib import Path
import re
from ._registry import WORKFLOWS, MODULES as MIGRATED_MODULES

MODULES = (
    "confoundry",
    "confoundry.data",
    "confoundry.data.rasters",
    "confoundry.causal",
    "confoundry.ocean",
    "confoundry.reports",
    "confoundry.validation",
    "confoundry.graphs",
    "confoundry.prediction",
    "confoundry.stratification",
    "confoundry.downloaders",
    "confoundry.ocean.features",
    "confoundry.ocean.evaluation",
)
MODULES = tuple(
    dict.fromkeys(
        (
            *MODULES,
            *(
                f"confoundry.{name}"
                for name in MIGRATED_MODULES.values()
                if not name.startswith("_")
            ),
            *(
                f"confoundry.downloaders.{name}"
                for name in (
                    "downloader",
                    "era5",
                    "spei",
                    "modis_ndvi",
                    "esacci_landcover",
                    "ecira",
                )
            ),
        )
    )
)
GUIDES = (
    "library",
    "residualization",
    "per_pixel_varlingam",
    "per_pixel_directlingam_interventions",
    "varlingam_reproduction",
    "varlingam_synthetic_validation",
    "varlingam_aridity_stratification",
    "varlingam_irrigation_stratification",
    "landcover_directlingam_analysis_README",
    "landcover_graph_validation_README",
)


def build_documentation(
    output: str | Path = "site", source: str | Path = "docs"
) -> Path:
    """Build API HTML and guides without reading any scientific datasets."""
    import pdoc.doc
    import pdoc.render
    import markdown2

    output, source = Path(output), Path(source)
    output.mkdir(parents=True, exist_ok=True)
    pdoc.render.configure(
        docformat="markdown",
        include_undocumented=False,
        footer_text="Confoundry API",
        search=False,
        show_source=False,
    )
    # pdoc reads module dictionaries rather than invoking PEP 562 attributes.
    # Resolve public lazy exports only for this documentation-build process.
    for name in MODULES:
        module = importlib.import_module(name)
        for attr in getattr(module, "__all__", ()):
            setattr(module, attr, getattr(module, attr))
    modules = {name: pdoc.doc.Module.from_name(name) for name in MODULES}
    for name, module in modules.items():
        destination = output / "api" / (name.replace(".", "/") + ".html")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            pdoc.render.html_module(module, modules), encoding="utf-8"
        )
    for asset in ("index.html", "architecture.html", "style.css"):
        (output / asset).write_text(
            (source / "site" / asset).read_text(), encoding="utf-8"
        )
    migration_rows = []
    for legacy, old_name, module, function, group, adapter, command in WORKFLOWS:
        api = (
            f"confoundry.{module}.{function}"
            if function
            else (
                "confoundry.data.fetch_dataframe"
                if legacy == "remote_dataframe"
                else "confoundry.ocean.simplify_database"
            )
        )
        link = f"api/confoundry/{module.replace('.', '/')}.html"
        if function:
            link += f"#{function}"
        migration_rows.append(
            f"<tr><td><code>{escape(legacy)}</code></td>"
            f'<td><a href="{link}"><code>{escape(api)}</code></a></td>'
            f"<td><code>confoundry {escape(command)}</code></td></tr>"
        )
    architecture = output / "architecture.html"
    architecture.write_text(
        architecture.read_text().replace(
            "<!-- WORKFLOW_ROWS -->", "\n".join(migration_rows)
        ),
        encoding="utf-8",
    )
    guides = output / "guides"
    guides.mkdir(exist_ok=True)
    links = []
    for name in GUIDES:
        text = (source / f"{name}.md").read_text()
        text = re.sub(r"\]\(([^():]+)\.md\)", r"](\1.html)", text)
        body = markdown2.markdown(text, extras=["fenced-code-blocks", "tables"])
        title = name.replace("_", " ").replace("README", "").strip()
        page = (
            f'<!doctype html><html lang="en"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{escape(title)} · Confoundry</title><link rel="stylesheet" href="../style.css">'
            f'<main class="guide"><nav><a href="../index.html">Confoundry</a> / Workflow guide</nav>'
            f"{body}</main></html>"
        )
        (guides / f"{name}.html").write_text(page, encoding="utf-8")
        links.append(f'<li><a href="{name}.html">{escape(title)}</a></li>')
    (guides / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Workflow guides · Confoundry</title><link rel="stylesheet" href="../style.css">'
        '<main class="guide"><nav><a href="../index.html">Confoundry</a></nav>'
        "<h1>Workflow guides</h1><p>Detailed scientific procedures and the preserved module commands.</p><ul>"
        + "".join(links)
        + "</ul></main></html>",
        encoding="utf-8",
    )
    (output / ".nojekyll").touch()
    return output / "index.html"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("site"))
    parser.add_argument("--source", type=Path, default=Path("docs"))
    args = parser.parse_args(argv)
    print(build_documentation(args.output, args.source))


if __name__ == "__main__":
    main()
