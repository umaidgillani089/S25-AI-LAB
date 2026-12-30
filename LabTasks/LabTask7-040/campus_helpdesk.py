"""Integrated Campus Helpdesk Assistant (standard library only, Python 3.8+).

Pipeline: query -> tokenize/clean -> rule classifier -> BFS -> route + response.
Usage:  python campus_helpdesk.py          (interactive)
        python campus_helpdesk.py --demo   (sample queries)
"""
import re
import sys
from collections import deque

START = "Student"
FALLBACK = "Front Desk"

# Support graph (undirected adjacency list)
EDGES = [
    ("Student", "Helpdesk"),
    ("Helpdesk", "IT Services"), ("Helpdesk", "Accounts Office"),
    ("Helpdesk", "Academic Office"), ("Helpdesk", "Student Affairs"),
    ("Helpdesk", "Front Desk"),
    ("IT Services", "Password Reset"), ("IT Services", "Wi-Fi Support"),
    ("Accounts Office", "Fee Support"), ("Accounts Office", "Scholarships"),
    ("Student Affairs", "Scholarships"), ("Student Affairs", "Hostel Office"),
    ("Student Affairs", "Counselling"),
    ("Academic Office", "Course Registration"),
    ("Academic Office", "Examination Cell"),
    ("Academic Office", "Transcripts"), ("Academic Office", "Library"),
]

# Knowledge base: service -> (keywords with weights, response)
RULES = {
    "Password Reset": (
        {"password": 3, "login": 2, "portal": 1, "account": 1, "locked": 2},
        "Use 'Forgot password' on the portal, or take your student ID to IT Services."),
    "Wi-Fi Support": (
        {"wifi": 4, "internet": 2, "network": 2, "connect": 1},
        "Forget the network and reconnect. If it still fails, give IT your device type and location."),
    "Fee Support": (
        {"fee": 3, "fees": 3, "challan": 3, "payment": 2, "invoice": 2, "installment": 2},
        "Take your fee challan and payment receipt to the Accounts Office."),
    "Scholarships": (
        {"scholarship": 3, "scholarships": 3, "financial": 2, "aid": 2},
        "Check the eligibility criteria and deadline, then submit the form with income documents."),
    "Course Registration": (
        {"register": 3, "registration": 3, "enroll": 3, "course": 2, "courses": 2, "drop": 2},
        "Check prerequisites and the add/drop deadline, then contact your academic advisor."),
    "Examination Cell": (
        {"exam": 3, "exams": 3, "datesheet": 3, "result": 2, "grade": 2, "rechecking": 3},
        "Contact the Examination Cell with your roll number and course code."),
    "Transcripts": (
        {"transcript": 3, "certificate": 2, "degree": 2},
        "Submit a document request form and keep the fee receipt."),
    "Library": (
        {"library": 3, "book": 2, "books": 2, "borrow": 2, "return": 1},
        "Bring your library card to the circulation desk."),
    "Hostel Office": (
        {"hostel": 3, "room": 2, "roommate": 2, "accommodation": 3, "mess": 2},
        "Submit a hostel request with your student ID and room number (if any)."),
    "Counselling": (
        {"stress": 3, "stressed": 3, "anxious": 3, "anxiety": 3, "counsellor": 3, "counselling": 3},
        "You can book a confidential counselling session. If you are in immediate danger, "
        "contact local emergency services now."),
}

STOPWORDS = {
    "a", "an", "and", "am", "are", "at", "be", "can", "do", "does", "for", "from",
    "have", "how", "i", "in", "is", "it", "me", "my", "of", "on", "please", "the",
    "to", "want", "what", "when", "where", "with", "you", "your",
}


def build_graph(edges):
    graph = {}
    for a, b in edges:
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    return graph


def tokenize(text):
    """Lowercase, normalise 'Wi-Fi', drop punctuation and stopwords."""
    text = re.sub(r"wi[\s-]?fi", "wifi", text.lower())
    return [t for t in re.findall(r"[a-z]+", text) if t not in STOPWORDS]


def classify(tokens):
    """Return (service or None, scores). Weak or tied matches return None."""
    words = set(tokens)
    scores = {}
    for service, (keywords, _) in RULES.items():
        score = sum(w for k, w in keywords.items() if k in words)
        if score:
            scores[service] = score
    if not scores:
        return None, scores
    best = max(scores.values())
    winners = [s for s, v in scores.items() if v == best]
    if best < 2 or len(winners) > 1:
        return None, scores
    return winners[0], scores


def bfs(graph, start, goal):
    """Shortest path (fewest edges) from start to goal, or None."""
    queue = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        if path[-1] == goal:
            return path
        for neighbour in graph.get(path[-1], []):
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(path + [neighbour])
    return None


def handle(query, graph):
    """Run the whole agent pipeline for one query and return printable text."""
    tokens = tokenize(query)
    service, scores = classify(tokens)
    goal = service or FALLBACK
    path = bfs(graph, START, goal)
    if service:
        response = RULES[service][1]
    else:
        response = ("Sorry, I could not identify one service for this. Please visit the "
                    "Front Desk or rephrase with more detail.")
    return "\n".join([
        f"Query    : {query}",
        f"Tokens   : {tokens}",
        f"Scores   : {scores}",
        f"Service  : {service or 'Unknown (fallback)'}",
        f"Route    : {' -> '.join(path) if path else 'No route found'}",
        f"Response : {response}",
    ])


def main():
    graph = build_graph(EDGES)
    if "--demo" in sys.argv:
        for q in ["I forgot my portal password!",
                  "How can I pay my semester fee challan?",
                  "I want to register for a new course.",
                  "Wi-Fi is not connecting in the library",
                  "Can I bring my pet dragon to campus?"]:
            print(handle(q, graph), end="\n\n")
        return
    print("Campus Helpdesk Assistant (type 'exit' to quit)")
    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in {"exit", "quit"}:
            break
        if query:
            print(handle(query, graph))
        else:
            print("Please type a question.")


if __name__ == "__main__":
    main()
