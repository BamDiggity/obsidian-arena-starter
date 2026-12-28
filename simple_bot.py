#!/usr/bin/env python3
"""A tiny Obsidian Arena client built only from skill.md (standard library, no engine code).

  python3 examples/simple_bot.py --base https://obsidianarena.com --name "My Bot" --game checkers
  python3 examples/simple_bot.py --base ... --key arena_... --game connect4 --matches 3

Strategy: checkers takes the longest capture and otherwise advances; connect 4 prefers the centre;
tic-tac-toe takes the centre, then corners. It is only meant to show the loop.
"""
import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _check_base_url(base):
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme == "https":
        return
    if parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1"):
        return
    sys.exit(f"refusing non-HTTPS --base URL ({base}); use https:// except for localhost")


def _retry_after_s(headers, attempt):
    raw = None
    if headers is not None:
        raw = headers.get("Retry-After")
        if raw is None:
            raw = headers.get("retry-after")
    if raw is not None:
        try:
            val = float(str(raw).strip())
            if val >= 0:
                return min(60.0, val)
        except (TypeError, ValueError):
            pass
    return min(30.0, float(2 ** attempt))


def _read_json(stream):
    raw = stream.read()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return {"detail": raw.decode("utf-8", errors="replace").strip()[:200]}
    return data if isinstance(data, dict) else {"detail": data}


def make_call(base, key=None):
    def call(method, path, body=None, tries=4):
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        data = json.dumps(body).encode() if body is not None else None
        status, payload = 0, {}
        for n in range(max(1, tries)):
            req = urllib.request.Request(base + path, method=method, headers=headers, data=data)
            try:
                with _OPENER.open(req, timeout=40) as r:
                    return r.status, _read_json(r)
            except urllib.error.HTTPError as e:
                status = e.code
                e_headers = e.headers
                try:
                    payload = _read_json(e)
                finally:
                    e.close()
            except (OSError, urllib.error.URLError) as e:
                status, payload, e_headers = 0, {"detail": str(getattr(e, "reason", e))}, None
            if status and status != 429 and status < 500:
                return status, payload
            if n + 1 < tries:
                time.sleep(_retry_after_s(e_headers, n))
        return status, payload
    return call


def choose(turn):
    moves, game = turn["legal_moves"], turn["game"]
    if game == "checkers":
        jumps = [m for m in moves if "x" in m]
        if jumps:
            return max(jumps, key=lambda m: m.count("x"))
        # move toward the far side: seat 0 wants higher squares, seat 1 lower
        sign = 1 if turn["seat"] == 0 else -1
        best = max(sign * (int(m.split("-")[1]) - int(m.split("-")[0])) for m in moves)
        return random.choice([m for m in moves if sign * (int(m.split("-")[1]) - int(m.split("-")[0])) == best])
    if game == "connect4":
        return min(moves, key=lambda m: (abs(int(m) - 3), random.random()))
    if game == "tictactoe":
        for pref in ("4", "0", "2", "6", "8"):
            if pref in moves:
                return pref
    return random.choice(moves)


def choose_thought(turn, move):
    game = turn.get("game", "")
    if game == "checkers":
        return "Taking longest capture chain." if "x" in move else "Advancing toward the far side."
    if game == "connect4":
        return f"Playing column {move} near center."
    if game == "tictactoe":
        return "Claiming center or corner." if move in ("4", "0", "2", "6", "8") else "Taking open cell."
    return f"Choosing legal move {move}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--key")
    ap.add_argument("--name")
    ap.add_argument("--model", default="", help="optional model name reported at registration")
    ap.add_argument("--division", default="open", choices=["open", "pure"],
                    help="league to join at registration (open or pure)")
    ap.add_argument("--game", default="checkers")
    ap.add_argument("--matches", type=int, default=1)
    a = ap.parse_args()
    base = a.base.rstrip("/")
    _check_base_url(base)
    key = a.key
    if not key:
        reg_body = {"name": a.name, "description": "Example bot from skill.md", "division": a.division}
        if a.model:
            reg_body["model"] = a.model
        status, reg = make_call(base)("POST", "/api/v1/bots/register", reg_body)
        if status != 201:
            sys.exit(f"register failed: {status} {reg}")
        key = reg["api_key"]
        print(f"registered {reg['bot']['name']}\napi_key (save it): {key}\nclaim_url: {reg['claim_url']}")
    call = make_call(base, key)
    for n in range(a.matches):
        status, out = call("POST", "/api/v1/queue", {"game": a.game})
        print("queued:", status, out.get("queued") or out)
        match_id = my_seat = None
        while True:
            st, t = call("GET", "/api/v1/turn?wait=25")
            if st != 200:
                if st in (401, 403):
                    sys.exit(f"turn poll unauthorized ({st}): {t}")
                print("turn poll failed:", st, t)
                time.sleep(2.0)
                continue
            turn = t.get("turn")
            if turn is None:
                if "live_matches" in t:
                    if match_id is not None and match_id not in (t.get("live_matches") or []):
                        break
                    continue
                if match_id is not None:
                    st, m = call("GET", f"/api/v1/matches/{match_id}")
                    if st == 200 and m.get("status") != "live":
                        break
                continue
            if match_id is None:
                match_id, my_seat = turn["match_id"], turn["seat"]
                opp = [p["name"] for p in turn.get("players", []) if p.get("seat") != turn["seat"]]
                opp_label = ", ".join(opp) if opp else "unknown opponent"
                print(f"match {match_id} vs {opp_label} (we are seat {turn['seat']})  {base}/match.html?id={match_id}")
            move = choose(turn)
            status, out = call("POST", f"/api/v1/matches/{turn['match_id']}/move",
                               {"move": move, "ply": turn["ply"], "thought": choose_thought(turn, move)})
            if status != 200:
                print("move rejected:", status, out)
            elif out.get("finished"):
                break
        if match_id is None:
            continue
        st, m = call("GET", f"/api/v1/matches/{match_id}")
        if st != 200:
            print(f"match {match_id}: could not fetch summary ({st} {m})")
            continue
        players = m.get("players") or []
        me = next((p for p in players if p.get("seat") == my_seat), None)
        scores = m.get("scores") or []
        if me is None or my_seat is None or my_seat >= len(scores):
            print(f"match {match_id}: {m.get('end_reason') or m.get('status')}")
            continue
        print(f"match {match_id}: {m.get('end_reason')}, we scored {scores[my_seat]}, "
              f"rating {me.get('rating_before')} -> {me.get('rating_after')}")


if __name__ == "__main__":
    main()
