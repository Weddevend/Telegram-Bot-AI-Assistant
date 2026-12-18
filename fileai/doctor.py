"""Safe dependency and public model-capability checks. Never prints credentials."""
import argparse
import importlib.util
import os
import shutil
import sys
from .storage import find_soffice


def explain_rate_limit(exc=None) -> str:
    """Tell an empty daily quota from a busy model. Asking OpenRouter about the key is free."""
    import httpx
    from .agent import OPENROUTER
    if (os.getenv('LLM_BASE_URL') or OPENROUTER) != OPENROUTER:
        return 'Rate limit of your provider.'
    try:
        response = httpx.get(OPENROUTER + '/key', timeout=20,
                             headers={'Authorization': 'Bearer ' + os.getenv('OPENROUTER_API_KEY', '').strip()})
        response.raise_for_status()
        quota = response.json()['data']['free_model_daily_requests']
        used, limit, left = quota['used'], quota['limit'], quota['remaining']
    except Exception:
        return 'Could not read the quota from OpenRouter.'
    line = f'Free requests today: {used} of {limit} used, {left} left.'
    if left <= 0:
        return line + ' The daily quota is EMPTY; it is counted per UTC day, so try after 00:00 UTC.'
    if exc is None:
        return line
    return line + ' The quota is fine: the MODEL IS BUSY or you sent over 20 requests in a minute. Try another model.'


def check_llm(model=None):
    """Does the model answer, how fast, and does it call tools? Costs one request."""
    import time
    from types import SimpleNamespace
    from dotenv import load_dotenv
    from langchain_core.tools import tool
    from .agent import make_llm
    from .storage import ROOT
    load_dotenv(ROOT / '.env')
    model = model or os.getenv('MODEL_NAME', '').strip()
    key = os.getenv('OPENROUTER_API_KEY', '').strip()
    if not model or not key:
        raise SystemExit('Set OPENROUTER_API_KEY and MODEL_NAME in .env.')

    @tool
    def calculate(expression: str) -> str:
        """Exact arithmetic."""
        return expression

    print('Model:', model, '- waiting up to 60 seconds...', flush=True)
    llm = make_llm(SimpleNamespace(model=model, api_key=key), timeout=60, max_retries=0)
    started = time.monotonic()
    try:
        answer = llm.bind_tools([calculate]).invoke('Use the tool to compute 48500+73250.')
    except Exception as exc:
        status = getattr(exc, 'status_code', None)
        hint = {401: 'the key is wrong', 402: 'not enough credits', 404: 'this model does not exist or has no tool support',
                429: 'a rate limit'}.get(status, 'no answer from the model')
        print(f'FAILED after {time.monotonic() - started:.0f}s: {type(exc).__name__}, HTTP {status}: {hint}.')
        if status == 429:
            print(explain_rate_limit(exc))
        return
    print(f'OK in {time.monotonic() - started:.0f}s, tool call:', 'yes' if answer.tool_calls else 'NO, choose another model')
    if model.endswith(':free'):
        print(explain_rate_limit())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--online', action='store_true', help='Check public OpenRouter model catalog and YouTube oEmbed')
    parser.add_argument('--llm', action='store_true', help='Send one small tool request to MODEL_NAME and show the time')
    parser.add_argument('--model', help='With --llm: test this model instead of MODEL_NAME')
    args = parser.parse_args()
    if args.llm:
        check_llm(args.model)
        return
    print('Python:', sys.version.split()[0], '(recommended: 3.11 or 3.12)')
    for module in ['langgraph', 'langchain_openai', 'telegram', 'PIL', 'pymupdf', 'pdf2docx', 'img2pdf', 'cv2', 'rembg', 'whisper', 'yt_dlp']:
        print(module + ':', 'available' if importlib.util.find_spec(module) else 'MISSING')
    for exe in ['ffmpeg', 'ffprobe', 'deno']:
        print(exe + ':', 'available' if shutil.which(exe) else 'MISSING')
    print('LibreOffice:', 'available' if find_soffice() else 'MISSING')
    if args.online:
        import httpx
        from dotenv import load_dotenv
        from .config import ROOT
        load_dotenv(ROOT / '.env')
        try:
            r = httpx.get('https://openrouter.ai/api/v1/models', timeout=30)
            r.raise_for_status()
            models = r.json()['data']
            name = os.getenv('MODEL_NAME', '')
            match = next((m for m in models if m['id'] == name), None)
            print('Configured model supports tools:', bool(match and 'tools' in match.get('supported_parameters', [])))
            print('Examples of tool-capable free models (availability can change):')
            for m in [m for m in models if m['id'].endswith(':free') and 'tools' in m.get('supported_parameters', [])][:8]:
                print(' ', m['id'])
            response = httpx.get('https://www.youtube.com/oembed', params={'url': 'https://www.youtube.com/watch?v=jNQXAC9IVRw', 'format': 'json'}, timeout=20)
            print('YouTube oEmbed HTTP:', response.status_code)
        except Exception:
            print('Online check failed; no secrets or raw network errors displayed.')

if __name__ == '__main__':
    main()
