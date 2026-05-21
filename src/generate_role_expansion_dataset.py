"""
generate_role_expansion_dataset.py

Membuat dataset eksperimen TERPISAH untuk role tambahan:
AI Engineer, ML Engineer, Front End Developer, Back End Developer,
Full-Stack Developer, Mobile Developer, dan Project Management.

Catatan:
- Dataset ini tidak digabung dengan dataset awal.
- Semua baris diberi Data_Source = Synthetic_Role_Expansion agar transparan.
- Tujuan: testing coverage kategori, dashboard, dan baseline eksplorasi awal.
"""

from __future__ import annotations

from pathlib import Path
import random
import re
import pandas as pd

SEED = 42
ROWS_PER_CATEGORY = 120
random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "Dataset_Role_Expansion_V1.csv"

ROLE_GROUP = {
    "AI Engineer": "Data & AI",
    "ML Engineer": "Data & AI",
    "Front End Developer": "Software Engineering",
    "Back End Developer": "Software Engineering",
    "Full-Stack Developer": "Software Engineering",
    "Mobile Developer": "Software Engineering",
    "Project Management": "Project & Management",
}

NAMES = [
    "Alya Pratama", "Bima Santoso", "Clara Wijaya", "Dimas Saputra", "Eka Lestari",
    "Farhan Aditya", "Gita Maharani", "Hana Putri", "Ivan Gunawan", "Jasmine Aurelia",
    "Kevin Nathan", "Laras Ayuning", "Moses Kurnia", "Nadia Permata", "Oscar Hartono",
    "Putri Anggraeni", "Rafi Maulana", "Salsa Kirana", "Tania Rahma", "Yoga Wiratama",
    "Zahra Aulia", "Andre Wicaksono", "Citra Dewi", "Reno Mahendra", "Maya Salsabila",
]

CITIES = [
    "Jakarta", "Bandung", "Surabaya", "Yogyakarta", "Malang", "Semarang", "Denpasar",
    "Tangerang", "Bekasi", "Sidoarjo", "Depok", "Medan", "Makassar", "Remote",
]

EDUCATIONS = [
    "Informatics", "Computer Science", "Information Systems", "Software Engineering",
    "Data Science", "Electrical Engineering", "Industrial Engineering", "Business Information Systems",
]

COMPANY_TYPES = [
    "fintech startup", "e-commerce platform", "health technology company", "logistics provider",
    "software house", "education technology team", "enterprise IT division", "digital consulting firm",
    "SaaS product company", "telecommunication company", "manufacturing technology unit",
]

ROLE_CONFIG = {
    "AI Engineer": {
        "keywords": ["generative AI", "LLM", "prompt engineering", "RAG", "vector database", "LangChain", "OpenAI API", "model evaluation", "MLOps", "Python"],
        "tools": ["Python", "PyTorch", "TensorFlow", "Hugging Face", "LangChain", "FastAPI", "Docker", "Pinecone", "FAISS", "GitHub"],
        "tasks": [
            "built AI-powered features for document understanding and conversational search",
            "designed retrieval augmented generation pipelines for internal knowledge bases",
            "evaluated prompt quality, hallucination risk, latency, and answer relevance",
            "integrated language model APIs into production prototypes and internal tools",
            "created monitoring scripts for model responses, token usage, and user feedback",
        ],
        "outcomes": [
            "reduced manual review time for support documents",
            "improved prototype accuracy during internal evaluation",
            "helped product teams validate AI use cases faster",
            "standardized prompt templates and evaluation notes for future experiments",
        ],
    },
    "ML Engineer": {
        "keywords": ["machine learning", "classification", "regression", "feature engineering", "model training", "scikit-learn", "XGBoost", "model deployment", "experiment tracking", "Python"],
        "tools": ["Python", "pandas", "scikit-learn", "XGBoost", "MLflow", "Jupyter", "NumPy", "SQL", "FastAPI", "Docker"],
        "tasks": [
            "trained supervised learning models for classification and prediction problems",
            "prepared datasets through cleaning, feature engineering, and validation checks",
            "compared baseline models using accuracy, precision, recall, and F1-score",
            "deployed lightweight model services for testing by product and analytics teams",
            "documented model assumptions, data limitations, and retraining requirements",
        ],
        "outcomes": [
            "increased consistency of prediction experiments",
            "reduced repeated manual data preparation steps",
            "created a reusable baseline pipeline for future machine learning tasks",
            "improved collaboration between analytics and software teams",
        ],
    },
    "Front End Developer": {
        "keywords": ["React", "Next.js", "JavaScript", "TypeScript", "HTML", "CSS", "Tailwind", "responsive UI", "component design", "accessibility"],
        "tools": ["React", "Next.js", "TypeScript", "JavaScript", "Tailwind CSS", "Vite", "Figma", "GitHub", "Vercel", "Chrome DevTools"],
        "tasks": [
            "developed responsive user interfaces from wireframes and product requirements",
            "built reusable components, navigation layouts, forms, and dashboard pages",
            "optimized front end performance, accessibility, and cross-device consistency",
            "integrated REST API responses into interactive UI states and data tables",
            "collaborated with designers and backend developers to improve user experience",
        ],
        "outcomes": [
            "improved page usability across mobile and desktop screens",
            "reduced duplicate UI code through reusable component patterns",
            "helped speed up product iteration and visual testing",
            "delivered cleaner user flows for internal and public-facing pages",
        ],
    },
    "Back End Developer": {
        "keywords": ["API development", "database", "Node.js", "Express", "authentication", "REST API", "PostgreSQL", "server-side logic", "testing", "security"],
        "tools": ["Node.js", "Express", "NestJS", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Docker", "Postman", "GitHub Actions"],
        "tasks": [
            "developed REST API endpoints for authentication, user management, and transactions",
            "designed database schemas, query logic, and service-layer validation",
            "implemented backend testing, error handling, logging, and access control",
            "optimized API response time and reduced unnecessary database queries",
            "collaborated with frontend teams to define payload structure and endpoint behavior",
        ],
        "outcomes": [
            "improved backend reliability during internal product testing",
            "reduced API errors through clearer validation and exception handling",
            "created maintainable service modules for future feature development",
            "supported smoother integration between frontend and backend applications",
        ],
    },
    "Full-Stack Developer": {
        "keywords": ["full-stack", "React", "Next.js", "Node.js", "API", "database", "authentication", "deployment", "Git", "cloud"],
        "tools": ["Next.js", "React", "Node.js", "Express", "PostgreSQL", "Prisma", "Tailwind CSS", "Vercel", "Docker", "GitHub"],
        "tasks": [
            "built end-to-end web features from database schema to user interface",
            "implemented authentication, dashboard pages, API routes, and form workflows",
            "managed deployment configuration, environment variables, and release fixes",
            "debugged issues across frontend components, backend services, and database queries",
            "translated client requirements into working product increments and prototypes",
        ],
        "outcomes": [
            "delivered complete features with fewer handoff delays",
            "improved maintainability by aligning frontend and backend structures",
            "supported faster prototyping for business and product teams",
            "strengthened release stability through practical debugging and deployment checks",
        ],
    },
    "Mobile Developer": {
        "keywords": ["mobile application", "React Native", "Flutter", "Android", "iOS", "mobile UI", "API integration", "offline storage", "push notification", "app performance"],
        "tools": ["React Native", "Flutter", "Dart", "Kotlin", "Firebase", "Android Studio", "Xcode", "SQLite", "REST API", "GitHub"],
        "tasks": [
            "developed mobile application screens for Android and cross-platform use cases",
            "integrated APIs, authentication flows, local storage, and notification features",
            "improved app performance, navigation structure, and responsive mobile layouts",
            "tested mobile features on emulator and physical devices before release",
            "collaborated with backend teams to align endpoints with mobile data requirements",
        ],
        "outcomes": [
            "improved user experience for mobile-first workflows",
            "reduced common bugs in navigation and API error states",
            "supported faster testing cycles for Android and cross-platform releases",
            "created reusable mobile components for future feature development",
        ],
    },
    "Project Management": {
        "keywords": ["project management", "agile", "scrum", "timeline", "stakeholder", "risk management", "backlog", "sprint planning", "coordination", "reporting"],
        "tools": ["Jira", "Trello", "Notion", "Microsoft Project", "Google Workspace", "Slack", "Asana", "Excel", "Miro", "PowerPoint"],
        "tasks": [
            "coordinated project timelines, task ownership, stakeholder updates, and delivery risks",
            "facilitated sprint planning, backlog review, meeting notes, and progress reporting",
            "tracked milestones, dependencies, blockers, and follow-up actions across teams",
            "prepared documentation for product requirements, weekly reports, and decision logs",
            "aligned technical teams, business users, and external partners around delivery targets",
        ],
        "outcomes": [
            "improved visibility of project progress and team priorities",
            "reduced coordination gaps through structured documentation and follow-up",
            "helped teams deliver milestones with clearer accountability",
            "supported better communication between technical and non-technical stakeholders",
        ],
    },
}

TEMPLATES = [
    "{name} is a {education} graduate based in {city} with {years} years of experience in {category}. The candidate worked with {company_type} teams and used {tools}. Main responsibilities included {task1}, {task2}, and {task3}. Key strengths include {keywords}. The work contributed to {outcome1} and {outcome2}.",
    "Experienced {category} focused on {keywords}. {name} has worked in a {company_type} environment, applying {tools} to solve practical product and engineering problems. The candidate regularly {task1}, {task2}, and {task3}. This profile shows strong collaboration, documentation, analytical thinking, and delivery discipline. Results included {outcome1} and {outcome2}.",
    "{name} has a background in {education} and practical experience as a {category}. In recent projects, the candidate used {tools} while supporting a {company_type}. Responsibilities covered {task1}, {task2}, and {task3}. The profile emphasizes {keywords}, communication with cross-functional teams, and continuous improvement. Notable impact included {outcome1} and {outcome2}.",
    "Candidate profile for {name}, a {category} with experience in {company_type} projects. Technical exposure includes {tools}. The candidate is familiar with {keywords} and has handled work such as {task1}, {task2}, and {task3}. The work helped {outcome1}, while also {outcome2}. This resume indicates readiness for role-focused technology projects.",
]

def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

rows = []
seen_text = set()
cv_id = 1

for category, cfg in ROLE_CONFIG.items():
    attempts = 0
    while sum(1 for row in rows if row["Category"] == category) < ROWS_PER_CATEGORY:
        attempts += 1
        if attempts > ROWS_PER_CATEGORY * 20:
            raise RuntimeError(f"Too many duplicate attempts for {category}")

        name = random.choice(NAMES)
        city = random.choice(CITIES)
        education = random.choice(EDUCATIONS)
        years = random.choice([1, 2, 3, 4, 5, 6])
        company_type = random.choice(COMPANY_TYPES)
        tools = ", ".join(random.sample(cfg["tools"], k=random.randint(4, 6)))
        keywords = ", ".join(random.sample(cfg["keywords"], k=random.randint(4, 6)))
        tasks = random.sample(cfg["tasks"], k=3)
        outcomes = random.sample(cfg["outcomes"], k=2)
        template_id = random.randint(1, len(TEMPLATES))
        template = TEMPLATES[template_id - 1]
        text = template.format(
            name=name,
            education=education,
            city=city,
            years=years,
            category=category,
            company_type=company_type,
            tools=tools,
            keywords=keywords,
            task1=tasks[0],
            task2=tasks[1],
            task3=tasks[2],
            outcome1=outcomes[0],
            outcome2=outcomes[1],
        )
        clean_text = normalize_space(text).lower()
        if clean_text in seen_text:
            continue
        seen_text.add(clean_text)
        word_count = len(clean_text.split())
        char_count = len(clean_text)
        rows.append({
            "ID_CV": f"RE_{cv_id:04d}",
            "Category": category,
            "Original_Category": category,
            "Role_Group": ROLE_GROUP[category],
            "Data_Source": "Synthetic_Role_Expansion",
            "Template_ID": f"T{template_id}",
            "Word_Count": word_count,
            "Char_Count": char_count,
            "Skills_Keywords": keywords,
            "Clean_Text": clean_text,
        })
        cv_id += 1

df = pd.DataFrame(rows)
# deterministic shuffle so dashboard does not group all identical categories first
shuffle_seed = SEED + 7
df = df.sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)
df["ID_CV"] = [f"RE_{i+1:04d}" for i in range(len(df))]
df.to_csv(OUT_CSV, index=False, encoding="utf-8")
print(f"Saved: {OUT_CSV}")
print(df.groupby(["Role_Group", "Category"]).size())
print(f"Rows: {len(df):,} | Duplicate Clean_Text: {df['Clean_Text'].duplicated().sum()}")
