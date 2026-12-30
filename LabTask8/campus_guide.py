"""Student Campus Guide.  Run: python campus_guide.py"""
from collections import deque

# 1. Support graph: each place lists the places it connects to
GRAPH = {
    "Helpdesk": ["Admin Block", "Academic Block"],
    "Admin Block": ["Fee Office", "IT Center"],
    "Academic Block": ["Library", "Exam Cell"],
    "Fee Office": [], "IT Center": [], "Library": [], "Exam Cell": [],
}

# 2. Keyword rules
KEYWORDS = {
    "Library": ["library", "book", "books", "borrow"],
    "Fee Office": ["fee", "fees", "challan", "payment"],
    "IT Center": ["wifi", "password", "internet", "portal"],
    "Exam Cell": ["exam", "exams", "result", "datesheet"],
}

RESPONSES = {
    "Library": "Take your student card to borrow or return books.",
    "Fee Office": "Bring your fee challan and payment receipt.",
    "IT Center": "Bring your student ID for password or internet help.",
    "Exam Cell": "Keep your roll number ready.",
}


def tokenize(query):
    """NLP: lowercase, remove punctuation, split into words."""
    query = query.lower().replace("wi-fi", "wifi")
    clean = ""
    for ch in query:
        clean += ch if ch.isalnum() else " "
    return clean.split()


def classify(tokens):
    """Agent decision: the service with the most keyword matches."""
    best_service, best_score = None, 0
    for service, words in KEYWORDS.items():
        score = 0
        for token in tokens:
            if token in words:
                score += 1
        if score > best_score:  # on a tie, the first service wins
            best_service, best_score = service, score
    return best_service


def bfs(start, goal):
    """Search: explore level by level using a queue."""
    queue = deque([[start]])  # queue of paths
    visited = {start}
    while queue:
        path = queue.popleft()  # oldest path first (FIFO)
        place = path[-1]
        if place == goal:
            return path
        for neighbour in GRAPH[place]:
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(path + [neighbour])
    return None


def answer(query):
    tokens = tokenize(query)
    service = classify(tokens)
    print("Query   :", query)
    print("Tokens  :", tokens)
    if service is None:
        print("Response: Sorry, I don't understand. Please ask at the Helpdesk.")
    else:
        print("Service :", service)
        print("Route   :", " -> ".join(bfs("Helpdesk", service)))
        print("Response:", RESPONSES[service])


if __name__ == "__main__":
    print("Student Campus Guide (type exit to quit)")
    while True:
        query = input("\nAsk: ")
        if query.strip().lower() == "exit":
            break
        answer(query)
