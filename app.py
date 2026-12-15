import os
import sys
from google import genai
from google.genai import types


def get_api_key() -> str:
  api_key = os.environ.get("GEMINI_API_KEY", "").strip()
  if not api_key:
    raise ValueError(
        "GEMINI_API_KEY environment variable missing. Please set it in your"
        " environment or GitHub Secrets."
    )
  return api_key


def get_business_name() -> str:
  # 1. Command line argument kudutha adha eduthukum (GitHub Actions / CLI)
  if len(sys.argv) > 1:
    cli_name = " ".join(sys.argv[1:]).strip()
    if cli_name:
      return cli_name

  # 2. Interactive-a user kitta kekkum (EOFError / empty input na default fallback)
  try:
    typed_name = input("Enter any business name: ").strip()
    return typed_name if typed_name else "Wakefit"
  except EOFError:
    return "Wakefit"


def extract_grounding_links(response) -> list[str]:
  links = []
  try:
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
      metadata = getattr(candidate, "grounding_metadata", None)
      chunks = getattr(metadata, "grounding_chunks", None) or []
      for chunk in chunks:
        web = getattr(chunk, "web", None)
        uri = getattr(web, "uri", None) if web else None
        if uri:
          title = getattr(web, "title", None) or "Public Source"
          item = f"- [{title}]({uri})"
          if item not in links:
            links.append(item)
  except Exception:
    pass
  return links


def build_research_prompt(business_name: str) -> str:
  return f"""
You are a Business Research Agent. Search public sources and write a concise, cited 1-page business brief for: "{business_name}".

Use these exact Markdown sections:
## 1. What They Sell
(Core products, services, and value proposition)

## 2. Target Customers
(Primary customer segments, B2B/B2C focus, and buyer profile)

## 3. Online Presence
(Website, social media, apps/marketplaces, or public footprint)

## 4. 3 Growth Ideas
(3 concrete, practical growth ideas tailored to this business)

## 5. Citations & Public Sources
(List the public sources/URLs referenced)

## 6. Unverified Points
(Flag claims, exact private metrics like current monthly revenue/margins, or unconfirmed details with [UNVERIFIED])

Rules:
- Keep the brief concise (~1 page / around 350–500 words).
- Rely only on verifiable public information; never fabricate URLs, funding numbers, or private stats.
- Include at least 2–3 specific items marked with [UNVERIFIED] in Section 6 whenever details are not publicly confirmed.
""".strip()


def generate_business_brief(client: genai.Client, business_name: str) -> str:
  response = client.models.generate_content(
      model="gemini-3.5-flash",
      contents=build_research_prompt(business_name),
      config=types.GenerateContentConfig(
          tools=[{"google_search": {}}],
          temperature=0.2,
      ),
  )

  brief = (response.text or "").strip()
  if not brief:
    raise RuntimeError("Model returned an empty response.")

  grounding_links = extract_grounding_links(response)
  if grounding_links:
    brief += "\n\n### Grounding Source Links\n" + "\n".join(grounding_links)

  return brief


def save_brief_to_file(
    business_name: str, brief: str, filename: str = "brief.md"
) -> str:
  content = f"# 1-Page Business Brief: {business_name}\n\n{brief}\n"
  with open(filename, "w", encoding="utf-8") as f:
    f.write(content)
  return filename


def main() -> None:
  api_key = get_api_key()
  business_name = get_business_name()
  client = genai.Client(api_key=api_key)

  print(f"Researching '{business_name}'...\n")
  brief = generate_business_brief(client, business_name)

  print("=" * 50)
  print(brief)
  print("=" * 50)

  saved_path = save_brief_to_file(business_name, brief)
  print(f"\nSaved brief to '{saved_path}'")


if __name__ == "__main__":
  try:
    main()
  except Exception as exc:
    print(f"Error: {exc}", file=sys.stderr)
    sys.exit(1)
