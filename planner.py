"""Step 4: turn predicted categories into an ordered plan using fixed templates."""
import re

# Order the work: data first, then server logic, then the API, then the screens.
ORDER = ["database", "backend", "api", "frontend"]

ROLE = {
    "database": "Database / backend developer",
    "backend": "Backend developer",
    "api": "Backend / API developer",
    "frontend": "Frontend developer",
}

CHECKLIST = {
    "database": ["Identify the entities and fields", "Draw the table relationships",
                 "Write the migration", "Add indexes for common lookups"],
    "backend": ["Write the business logic", "Validate inputs on the server",
                "Handle errors and log them", "Write unit tests for the logic"],
    "api": ["Define the endpoint path, method and payload", "Add authentication if needed",
            "Return consistent JSON errors", "Document the endpoint"],
    "frontend": ["Sketch the screen", "Build the components",
                 "Connect the screen to the API", "Check mobile layout and accessibility"],
}


def split_request(text):
    """Split a request into short task sentences on '.', ';', newlines and ' and then '."""
    parts = re.split(r"[.;\n]+|\band then\b", text)
    return [p.strip(" ,") for p in parts if len(p.strip()) > 3]


def build_plan(items):
    """items: list of (sentence, label, confidence). Returns markdown."""
    lines, step = [], 1
    for cat in ORDER:
        tasks = [(s, c) for s, l, c in items if l == cat]
        if not tasks:
            continue
        lines.append(f"### Step {step}: {cat.upper()}  ({ROLE[cat]})")
        for s, c in tasks:
            lines.append(f"- **Task:** {s}  _(confidence {c:.0%})_")
        lines.append("  - Checklist: " + "; ".join(CHECKLIST[cat]))
        step += 1
    lines.append("\n_This plan is a suggestion for a human to review and edit._")
    return "\n".join(lines)
