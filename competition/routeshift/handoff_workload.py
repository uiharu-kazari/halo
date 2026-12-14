"""Plan the entire workload with no access to labels. Timed paths all include a final feasibility check."""

from handoff import handoff
from routing import optimum, verify


def plan(problems, method, predict=None):
    assigned = []
    if method == "exact":
        paths = [optimum(t, d)[1] for t, d in problems]
    elif method == "full":
        assigned = list(range(len(problems)))
        paths = list(predict(problems))
    elif method in ("rule", "retry", "selective"):
        paths = [handoff(t, d)[0] for t, d in problems]
        if method != "rule":
            failed = [
                i
                for i, ((t, d), path) in enumerate(zip(problems, paths, strict=True))
                if not verify(t, d, path)["feasible"]
            ]
            if method == "retry":
                for i in failed:
                    paths[i] = handoff(*problems[i], deadline_first=True)[0]
            elif failed:
                assigned = failed
                batch = [problems[i] for i in failed]
                for i, replacement in zip(failed, predict(batch), strict=True):
                    paths[i] = replacement
    else:
        raise ValueError("Unknown strategy")
    checked = [verify(t, d, path) for (t, d), path in zip(problems, paths, strict=True)]
    if not all(trip["valid"] for trip in checked):
        raise ValueError("Invalid plan")
    return paths, assigned, sum(trip["feasible"] for trip in checked)
