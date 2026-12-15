# Business Research Agent

Takes any business name, searches public sources using Gemini with Google Search grounding, and generates a 1-page brief (`brief.md`) with citations and `[UNVERIFIED]` flags.

## Files
- `app.py`: Main research agent script
- `requirements.txt`: Python dependencies
- `.github/workflows/run.yml`: GitHub Actions workflow to run the agent and save `brief.md`

## Setup
1. Add `GEMINI_API_KEY` in **Settings -> Secrets and variables -> Actions**.
2. Go to **Actions -> Run Business Research Agent -> Run workflow**, enter a business name, and run.
