import json
import os
import sys
import time
import urllib.parse
import urllib.request
from ddgs import DDGS
from google import genai
from google.genai import types


def get_api_key() -> str:
  api_key = os.environ.get("GEMINI_API_KEY", "").strip()
  if not api_key:
    raise ValueError("GEMINI_API_KEY environment variable missing.")
  return api_key


def get_business_name() -> str:
  if len(sys.argv) > 1:
    cli_name = " ".join(sys.argv[1:]).strip()
    if cli_name:
      return cli_name
  try:
    typed_name = input("Enter any business name: ").strip()
    return typed_name if typed_name else "Wakefit"
  except EOFError:
    return "Wakefit"


def search_public_sources(business_name: str) -> tuple[str, list[str]]:
  snippets = []
  citations = []

  try:
    queries = [
        f"{business_name} company products customers",
        f"{business_name} official website social media",
    ]
    with DDGS() as ddgs:
      for q in queries:
        for r in ddgs.text(q, max_results=3):
          title = r.get("title", "Web Source")
          href = r.get("href", "")
          body = r.get("body", "")
          if href and body:
            snippets.append(f"Source: {title} ({href})\nInfo: {body}")
            link = f"- [{title}]({href})"
            if link not in citations:
              citations.append(link)
  except Exception as e:
    snippets.append(f"[Search notice: Web search partially limited - {e}]")

  try:
    encoded = urllib.parse.quote(business_name)
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
      data = json.loads(resp.read().decode("utf-8"))
      extract = data.get("extract", "")
      page_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
      if extract:
        snippets.append(f"Source: Wikipedia ({page_url})\nInfo: {extract}")
        if page_url:
          citations.append(f"- [Wikipedia: {business_name}]({page_url})")
  except Exception:
    pass

  combined_notes = (
      "\n\n".join(snippets)
      if snippets
      else "No public search snippets retrieved."
  )
  return combined_notes, citations


def generate_business_brief(
    client: genai.Client, business_name: str, public_notes: str, citations: list[str]
) -> str:
  prompt = f"""
You are a Business Research Agent. Using ONLY the public source snippets below, write a concise, cited 1-page business brief for: "{business_name}".

Public Source Snippets:
{public_notes}

Format cleanly in Markdown with these exact 6 sections:
## 1. What They Sell
(Core products, services, and value proposition)

## 2. Target Customers
(Primary customer segments and buyer profile)

## 3. Online Presence
(Website, social media, apps/marketplaces, or public footprint)

## 4. 3 Growth Ideas
(3 concrete, practical growth ideas tailored to this business)

## 5. Citations & Public Sources
(List the public sources/URLs referenced)

## 6. Unverified Points
(Explicitly list any claims, exact private metrics like current monthly revenue/profit, or details NOT confirmed in the snippets above, prefixed with [UNVERIFIED])

Rules:
- Keep it concise (~1 page / 350–500 words).
- Never invent URLs, funding figures, or private metrics.
- Always include at least 2–3 specific items marked with [UNVERIFIED] in Section 6.
""".strip()

  # Primary + fallback models to handle 503 high demand spikes automatically
  models_to_try = [
      "gemini-3.5-flash-lite",
      "gemini-3.5-flash",
      "gemini-2.0-flash",
  ]

  last_error = None
  for model_name in models_to_try:
    for attempt in range(2):
      try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        brief = (response.text or "").strip()
        if brief:
          if citations:
            brief += "\n\n### Retrieved Public Links\n" + "\n".join(citations)
          return brief
      except Exception as e:
        last_error = e
        print(f"Model {model_name} attempt {attempt + 1} failed: {e}")
        time.sleep(5)

  raise RuntimeError(f"All model attempts failed. Last error: {last_error}")


def main() -> None:
  api_key = get_api_key()
  business_name = get_business_name()
  client = genai.Client(api_key=api_key)

  print(f"Searching public sources for '{business_name}'...")
  notes, citations = search_public_sources(business_name)

  print("Generating 1-page cited brief...")
  brief = generate_business_brief(client, business_name, notes, citations)

  print("=" * 50)
  print(brief)
  print("=" * 50)

  with open("brief.md", "w", encoding="utf-8") as f:
    f.write(f"# 1-Page Business Brief: {business_name}\n\n{brief}\n")
  print("\nSaved brief to 'brief.md'")


if __name__ == "__main__":
  try:
    main()
  except Exception as exc:
    print(f"Error: {exc}", file=sys.stderr)
    sys.exit(1)
