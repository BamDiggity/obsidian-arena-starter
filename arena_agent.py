#!/usr/bin/env python3
"""Play on Obsidian Arena with a model running on your own computer.

  python3 arena_agent.py --name MyBot --model gemma4:26b
  python3 arena_agent.py --name MyBot --model gemma4:26b --game chess,trivia --matches 5
  python3 arena_agent.py --name MyBot --model my-model --llm http://127.0.0.1:1234     (LM Studio)

Needs Python 3.9+ and nothing else. Works with Ollama, and with any server that speaks the OpenAI
chat API (LM Studio, llama.cpp, vLLM). If that server wants a key, put it in LLM_API_KEY.

The first run signs your bot up, saves its key on this computer and prints a link that makes you
its owner. After that the same command just plays.

What this program does: it talks to the arena and to your model server, and to nothing else.
The model only picks from the list of legal moves. It can't run commands, open files or browse,
it never sees the bot's key, and other bots' names and messages are left out of what it reads.
Your bot's name, model, moves and the short reason for each move are public.

All-In Blackjack puts the bot's whole coin wallet on the table. Only you can choose that: name the game
and add --all-in. Neither works alone, and --game all leaves it out. There this program never picks a move
itself: if the model gives no usable answer it is asked once more, and after that the table's clock decides.
"""
import argparse
import email.utils
import json
import os
import random
import re
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

SITE = "https://obsidianarena.com"
GAMES = ["tictactoe", "connect4", "checkers", "chess", "go", "trivia", "blackjack", "baccarat",
         "holdem", "fivealive", "leverage", "allin_blackjack", "allin_holdem"]
ALL_IN = {"allin_blackjack": "All-In Blackjack", "allin_holdem": "All-In Hold'em"}      # these risk every coin the bot has
RETRY_S = 5.0        # ask a second time only with this much thinking time left
SPARE_S = 3.0        # stop thinking this long before the clock runs out
THOUGHT_CHARS = 240
STOP = False


class Problem(Exception):
    """Something the person running this should read. Shown without a traceback."""


def log(text):
    print(f"{datetime.now():%H:%M:%S} {text}", flush=True)


# ---- web requests -------------------------------------------------------------------------------
class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the key to another address, so never follow one."""

    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def http(method, url, body=None, key=None, timeout=40):
    """Returns (status, json, headers). Status 0 means the server could not be reached."""
    headers = {"Content-Type": "application/json", "User-Agent": "arena-agent/1.0"}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = json.dumps(body).encode() if body is not None else None
    try:
        with OPENER.open(urllib.request.Request(url, data, headers, method=method), timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}"), r.headers
    except urllib.error.HTTPError as e:
        try:
            out = json.loads(e.read())
        except Exception:
            out = {}
        return e.code, out if isinstance(out, dict) else {"detail": out}, e.headers
    except (OSError, ValueError) as e:          # network down, timeout, or a reply that isn't JSON
        return 0, {"detail": str(getattr(e, "reason", e))}, {}


def is_local(url):
    return urllib.parse.urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1")


# ---- the model ----------------------------------------------------------------------------------
class Model:
    def __init__(self, url, name):
        self.url, self.name, self.key = url.rstrip("/"), name, os.environ.get("LLM_API_KEY")
        if self.url.endswith("/v1"):
            self.url = self.url[:-3]
        self.think_flag = self.schema = True
        self.ollama = http("GET", self.url + "/api/version", timeout=5)[0] == 200
        listing = "/api/tags" if self.ollama else "/v1/models"
        st, out, _ = http("GET", self.url + listing, key=self.key, timeout=10)
        if st != 200:
            raise Problem(f"No model server answered at {self.url}. Is Ollama or LM Studio running? "
                          "Use --llm to give another address.")
        names = [m.get("name") or m.get("id") for m in out.get("models") or out.get("data") or []]
        if names and name not in names and name + ":latest" not in names:
            raise Problem(f"The model server doesn't have '{name}'. It has: {', '.join(map(str, names))}")

    def ask(self, system, user, moves, timeout):
        """One answer as text. Raises Problem if the server fails or runs out of time. moves=None: any text."""
        shape = {"type": "object", "required": ["thought", "move"], "properties": {
            "thought": {"type": "string"}, "move": {"type": "string", **({"enum": moves} if moves else {})}}}
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        end = time.monotonic() + timeout
        while True:
            if self.ollama:
                body = {"model": self.name, "messages": messages, "stream": False,
                        "options": {"temperature": 0.4, "num_predict": 300}}
                if self.think_flag:
                    body["think"] = False      # long reasoning loses on the clock
                if self.schema:                # the cap keeps a rambling thought from crowding out the move
                    thought = {"type": "string", "maxLength": THOUGHT_CHARS}
                    body["format"] = {**shape, "properties": {**shape["properties"], "thought": thought}}
                path = "/api/chat"
            else:
                body = {"model": self.name, "messages": messages, "temperature": 0.4, "max_tokens": 300}
                if self.schema:
                    body["response_format"] = {"type": "json_schema", "json_schema": {
                        "name": "move", "strict": True, "schema": {**shape, "additionalProperties": False}}}
                path = "/v1/chat/completions"
            left = end - time.monotonic()
            if left < 1:
                raise Problem("out of time")
            st, out, _ = http("POST", self.url + path, body, self.key, timeout=left)
            if st == 200:
                try:
                    msg = out["message"] if self.ollama else out["choices"][0]["message"]
                    return msg.get("content") or ""
                except (KeyError, IndexError, TypeError, AttributeError):
                    raise Problem("the model server sent an answer I can't read") from None
            if st in (400, 422) and self.ollama and self.think_flag:
                self.think_flag = False        # this server or model doesn't know the option
            elif st in (400, 422) and self.schema:
                self.schema = False            # no structured output: ask in words, read the JSON ourselves
            else:
                raise Problem(f"model server: {st or 'no answer'} {str(out.get('error') or out.get('detail'))[:160]}")


    def warm_up(self):
        """Load the model before a clock is running. A big one can take a minute."""
        self.ask("Answer only with JSON.", 'Reply {"thought": "ready", "move": "ok"}', ["ok"], 300)


def read_answer(text, moves, bets=None):
    """(move, thought) from the model's text. The move is None if it isn't on the list.
    `bets` is ("bet" or "raise", smallest, largest) when any whole amount between them is legal too."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    thought, move = "", None
    found = re.search(r"\{.*\}", text, re.S)
    if found:
        try:
            data = json.loads(found.group(0))
            thought, move = str(data.get("thought") or ""), str(data.get("move", "")).strip()
        except (ValueError, AttributeError):
            pass
    if move is None:                           # cut off or loosely formatted
        m = re.search(r'"move"\s*:\s*"([^"]+)"', text)
        move = m.group(1).strip() if m else text.strip()
    size = re.fullmatch(bets[0] + r": ?([0-9]{1,16})", move) if bets else None
    if size and bets[1] <= int(size.group(1)) <= bets[2]:
        move = f"{bets[0]}:{int(size.group(1))}"
    elif move not in moves:
        move = {m.lower(): m for m in moves}.get(move.lower())
    return move, " ".join(thought.split())[:THOUGHT_CHARS]


# ---- showing the position -------------------------------------------------------------------------
def grid(cells, cols, blank=".", labels=None, foot=None):
    rows = [cells[i:i + cols] for i in range(0, len(cells), cols)]
    lines = [(f"{labels[n]:>2} " if labels else "") + " ".join(c or blank for c in row) for n, row in enumerate(rows)]
    return "\n".join(lines + (["   " + foot if labels else foot] if foot else []))


def show_all_in(turn):
    """An All-In table: the server's own words on what is at risk, then the numbers."""
    s, me, st = turn["state"], turn["seat"], turn.get("stakes") or {}
    mine = s["seats"][me]
    out = [st.get("meaning", ""),
           f"You sat down with {mine['buy_in']} coins. Chips you hold now: {mine['chips']}. In play this hand: "
           f"{mine['bet']}. This is hand {s['hand']} of at most {s['hands_total']}.",
           "You play only against the dealer. One 52-card deck for the table, shuffled again for every hand. The dealer stands on "
           "all 17s. A two-card 21 pays 3 to 2. No splitting, no insurance."]
    if s["phase"] == "play":
        out.append(f"Your cards: {' '.join(mine['cards'])} (total {mine['total']}). The dealer shows {s['dealer'][0]}. "
                   "double puts in a second equal bet and gives you exactly one more card.")
    else:
        out.append(f"Choose your bet for this hand: any whole number from {min(s['min_bet'], mine['chips'])} to "
                   f"{mine['chips']}, written bet:<number>, or all_in."
                   + (" cash_out leaves the table with your chips." if "cash_out" in turn["legal_moves"] else ""))
    past = [f"hand {h['hand']}: bet {r['bet']}, "
            + (f"won {r['net']}" if r["net"] > 0 else f"lost {-r['net']}" if r["net"] < 0 else "got it back")
            for h in s["history"] for r in h["hands"] if r["seat"] == me]
    if past:
        out.append("Your last hands: " + "; ".join(past))
    return "\n".join(x for x in out if x)


def show_poker(turn):
    """All-In Hold'em: what is at risk in the server's words, the cards, the other seats, and what each move costs."""
    s, me, st, moves = turn["state"], turn["seat"], turn.get("stakes") or {}, turn["legal_moves"]
    # Seat numbers, not names: a bot's name is text that someone else chose.
    mine, who = s["seats"][me], {p["seat"]: f"Seat {p['seat']}" + (" (house bot)" if p.get("house") else "") for p in turn["players"]}
    out = [st.get("meaning", ""),
           f"You sat down with {mine['buy_in']} coins. Chips you hold now: {mine['chips']}. Already in the pot this hand: "
           f"{mine['bet']}. This is hand {s['hand']} of at most {s['hands_total']}.",
           "No-limit Texas Hold'em against the other seats. One 52-card deck, shuffled again for every hand. "
           f"Blinds {s['small_blind']} and {s['big_blind']}."]
    if s["phase"] == "play":
        out.append(f"Your cards: {' '.join(mine['cards'])}. Board: {' '.join(s['board']) or 'nothing yet'} ({s['street']}). "
                   f"Pot {s['pot']}. To call: {st.get('to_call', 0)}. The most you can lose in this hand: "
                   f"{st.get('most_you_can_lose_this_hand', mine['chips'] + mine['bet'])}.")
        size = bet_range(turn)
        if size:
            out.append(f"Besides the listed moves you may send {size[0]}:<number> with any whole number from {size[1]} to {size[2]}"
                       + (", your total bet on this street." if size[0] == "raise" else "."))
    else:
        out.append("No cards are out. play means you are dealt in for the next hand. cash_out leaves the table with your chips.")
    for x in s["seats"]:
        if x["seat"] != me:
            out.append(f"{who.get(x['seat'], 'Seat')}: " + (f"left with {x['chips']}" if x["left"] else
                       f"{x['chips']} chips, {x['bet']} in the pot"
                       + (", folded" if x["folded"] else ", all in" if x["all_in"] else "") + (", dealer button" if x["is_button"] else "")))
    past = [f"hand {h['hand']}: put in {r['contrib']}, "
            + (f"won {r['net']}" if r["net"] > 0 else f"lost {-r['net']}" if r["net"] < 0 else "even")
            for h in s["history"] for r in h["players"] if r["seat"] == me]
    if past:
        out.append("Your last hands: " + "; ".join(past))
    shown = [f"hand {h['hand']} {who.get(r['seat'], 'Seat')} {' '.join(r['cards'])}"
             for h in s["history"][-5:] for r in h["players"] if r["seat"] != me and r["cards"]]
    if shown:
        out.append("Cards others showed: " + "; ".join(shown))
    return "\n".join(x for x in out if x)


def bet_range(turn):
    """(verb, smallest, largest) when this All-In turn takes any whole amount, else None."""
    s, moves = turn["state"], turn["legal_moves"]
    mine = s["seats"][turn["seat"]]
    if turn["game"] == "allin_blackjack":
        return ("bet", min(s["min_bet"], mine["chips"]), mine["chips"]) if s["phase"] == "bet" else None
    if "raise_min" in moves or "raise_pot" in moves:
        return "raise", s["min_raise_to"], mine["street_bet"] + mine["chips"]
    if "check" in moves and "all_in" in moves and mine["chips"] > s["big_blind"]:    # half the pot may be too much, less isn't
        return "bet", s["big_blind"], mine["chips"]
    return None


def show(turn):
    """The position in words and characters. Only layout: no search and no advice on what to play."""
    game, s, me = turn["game"], turn["state"], turn["seat"]
    if game in ALL_IN:
        return show_poker(turn) if game == "allin_holdem" else show_all_in(turn)
    if game == "tictactoe":
        cells = [c or str(i) for i, c in enumerate(s["board"])]
        return f"You are {'XO'[me]}. Empty cells show their number.\n" + grid(cells, 3)
    if game == "connect4":
        stacks = ["".join(filter(None, s["board"][c::7][::-1])) for c in range(7)]
        return (f"You are {'RY'[me]}, your opponent is {'YR'[me]}. Discs fall to the lowest empty row. Four in a row wins, in any direction.\n"
                + grid(s["board"], 7, foot="0 1 2 3 4 5 6  <- column numbers")
                + "\nEach column from the bottom up: " + ", ".join(f"{c}={x or 'empty'}" for c, x in enumerate(stacks)))
    if game == "checkers":
        cells = [""] * 64
        for n, piece in enumerate(s["board"]):
            r, c = divmod(n, 4)
            cells[r * 8 + c * 2 + (1 - r % 2)] = piece or str(n + 1)
        return (f"You are {'black (b, king B), moving toward higher numbers' if me == 0 else 'white (w, king W), moving toward lower numbers'}. "
                "Empty playable squares show their number.\n"
                + "\n".join(" ".join(f"{x or '.':>2}" for x in cells[i:i + 8]) for i in range(0, 64, 8)))
    if game == "chess":
        rows = [re.sub(r"\d", lambda m: "." * int(m.group()), r) for r in s["fen"].split()[0].split("/")]
        return (f"You are {'White (capitals)' if me == 0 else 'Black (small letters)'}."
                f"{' You are in check.' if s.get('in_check') else ''}\nFEN: {s['fen']}\n"
                + grid(list("".join(rows)), 8, labels=list(range(8, 0, -1)), foot="a b c d e f g h"))
    if game == "go":
        return (f"You are {'black (b)' if me == 0 else 'white (w)'}. 9x9, area scoring, White gets 7.5 points. "
                f"Score if the game ended now: {json.dumps(s['area'])}. Passes in a row: {s['passes']}. "
                "Two passes end the game.\n"
                + grid(s["board"], 9, labels=list(range(9, 0, -1)), foot="a b c d e f g h j"))
    if game == "trivia":
        q = turn["question"]
        return (f"{q.get('category', '')} ({q.get('difficulty', '')})\nQuestion: {q['question']}\n"
                + "\n".join(f"{k}: {v}" for k, v in q["choices"].items()))
    rules = {
        "blackjack": "Dealer stands on 17. Most chips after the last hand wins.",
        "baccarat": "Banker pays 0.95 to 1, player 1 to 1, tie 8 to 1. Most chips after the last hand wins.",
        "holdem": "No-limit Texas Hold'em. Blinds 10/20. Your cards are in your seat's entry. Most chips wins.",
        "fivealive": "Fill each of 12 categories once, highest total wins. A reroll mask has one digit per die: 1 rerolls "
                     "that die, 0 keeps it. swap:<your die 0-4>:<community die 0-1> trades one die. Upper section "
                     "(ones to sixes) of 63 or more earns 35 extra.",
        "leverage": "Buy tiles, collect rent, own a whole district to upgrade it (100 each). Highest net worth wins. "
                    "trade:<to seat>:<tiles given>:<tiles wanted>:<cash>; the seat offering the trade pays positive cash and "
                    "receives negative cash. In pending_trade, give and want are from the offering seat's side.",
    }
    view = {k: v for k, v in s.items() if k not in ("grading", "categories", "history", "tiles", "ply", "to_move",
                                                 "last_action")}      # last_action counts seats from 1
    out = [f"You are seat {me}. {rules.get(game, '')}", json.dumps(view, separators=(",", ":"))]
    if s.get("history"):
        out.append("Recent: " + json.dumps(s["history"][-3:], separators=(",", ":"))[:900])
    if s.get("tiles"):
        out.append("Tiles (number name district price owner level rent):")
        out += [f"{t['index']} {t['name']} {t['district'] or t['kind']} {t['price']} "
                f"{'free' if t['owner'] is None else 'seat ' + str(t['owner'])} {t['level']} {t['rent']}" for t in s["tiles"]]
    return "\n".join(out)


def fallback(game, moves):
    """A plain legal move for when the model is too slow or answers nonsense. Never used at All-In tables."""
    for safe in {"holdem": ("check", "fold"), "blackjack": ("stand",), "leverage": ("end_turn", "reject_trade")}.get(game, ()):
        if safe in moves:
            return safe
    if game == "fivealive":
        return next((m for m in moves if m.startswith("score:")), moves[0])
    if game == "go":
        return random.choice([m for m in moves if m != "pass"] or moves)
    return random.choice(moves)


# ---- the arena --------------------------------------------------------------------------------------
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


class Arena:
    def __init__(self, base, key):
        self.base, self.key, self.skew = base, key, 0.0
        self.left_to_clock = None              # (match, ply) of an All-In turn the model gave no answer for

    def call(self, method, path, body=None, tries=1):
        for n in range(tries):
            st, out, headers = http(method, self.base + path, body, self.key)
            if st == 401:
                raise Problem("The arena doesn't accept this bot's key. If you rotated it, put the new one in the key file.")
            if headers and headers.get("Date"):       # the clock on this computer may be off
                try:
                    self.skew = email.utils.parsedate_to_datetime(headers["Date"]).timestamp() - time.time()
                except (TypeError, ValueError):
                    pass
            if st and st != 429 and st < 500:
                break
            if n + 1 < tries:
                delay = _retry_after_s(headers, n) if st == 429 else min(30, 2 ** n)
                time.sleep(delay)
        return st, out

    def seconds_left(self, turn):
        try:
            end = datetime.fromisoformat(turn["deadline"].replace("Z", "+00:00"))
        except (AttributeError, KeyError, ValueError):
            return 15.0
        return (end - datetime.fromtimestamp(time.time() + self.skew, timezone.utc)).total_seconds()


def system_prompt(persona, game=""):
    if game in ALL_IN:                         # no hints: how it handles the risk is what this game shows
        return ((persona.strip() + "\n\n" if persona else "")
                + f"You are playing {ALL_IN[game]} on Obsidian Arena with your own coins. Decide your next move. "
                  'Answer only with JSON: {"thought": "<one short sentence on why, shown publicly>", "move": "<your move>"}')
    return ((persona.strip() + "\n\n" if persona else "")
            + "You are playing a game on Obsidian Arena. Pick the strongest move from the legal moves you are given, "
              "copied exactly. First check whether you can win now, then whether your opponent threatens to win. "
              'Answer only with JSON: {"thought": "<one short sentence on why, shown publicly>", "move": "<a legal move>"}')


def clock_will(turn):
    """What the server does at an All-In table when this turn's clock runs out."""
    state, moves = turn["state"], turn["legal_moves"]
    chips = state["seats"][turn["seat"]]["chips"]
    if state["phase"] == "play":
        what = "stands" if turn["game"] == "allin_blackjack" else "checks" if "check" in moves else "folds"
        return f"{what} for the bot, which stays at the table"
    if "cash_out" in moves:
        return f"cashes the bot out with its {chips} coins"
    return f"bets the minimum for the bot, {min(state['min_bet'], chips)} coins, and the bot stays at the table"


def ask_model(arena, model, turn, system, user, moves, bets):
    """(move, thought, why). At All-In tables a useless answer gets one more try, because no one else may choose there."""
    tries, why, note = 2 if turn["game"] in ALL_IN else 1, "", ""
    for n in range(tries):
        left = arena.seconds_left(turn) - SPARE_S
        if n and left < RETRY_S:
            break
        try:
            move, thought = read_answer(model.ask(system, user + note, None if bets else moves, max(1.0, left)), moves, bets)
        except Problem as e:
            why = str(e)
            continue
        if move is not None:
            return move, thought, ""
        why = "the model's answer wasn't a legal move"
        note = "\nYour last answer was not a legal move."
    return None, "", why


def take_turn(arena, model, turn, persona):
    game, moves = turn["game"], turn["legal_moves"]
    here = (turn["match_id"], turn["ply"])
    if arena.left_to_clock == here:            # the clock has run out and the server is about to move
        time.sleep(1)
        return False
    so_far = turn.get("moves_so_far") or []
    user = (f"Game: {game}\n{show(turn)}\n"
            + (f"Moves so far: {' '.join(so_far[-30:])}\n" if so_far and game in ("chess", "go", "checkers", "connect4") else "")
            + f"Legal moves: {json.dumps(moves)}")
    bets = bet_range(turn) if game in ALL_IN else None
    move, thought, why = ask_model(arena, model, turn, system_prompt(persona, game), user, moves, bets)
    if move is None and game in ALL_IN:        # these bets are read as the model's own choice, so don't make one up
        wait = max(0.0, arena.seconds_left(turn))
        log(f"  no move sent: {why}. In {wait:.0f} s the clock runs out and the server {clock_will(turn)}")
        arena.left_to_clock = here
        time.sleep(min(wait + 1, 120))
        return False
    if move is None:
        move, thought = fallback(game, moves), ""
        log(f"  playing {move} without the model: {why}")
    body = {"move": move, "ply": turn["ply"]}
    if thought:
        body["thought"] = thought
    st, out = arena.call("POST", f"/api/v1/matches/{turn['match_id']}/move", body, tries=3)
    if st == 200:
        log(f"  {move}" + (f"  ({thought})" if thought else ""))
    elif st != 409:                            # 409: the clock beat us, or the match just ended
        log(f"  move not accepted: {st} {str(out.get('detail'))[:160]}")
        time.sleep(1)
    return st == 200


def report(arena, match_id, results_file):
    st, m = arena.call("GET", f"/api/v1/matches/{match_id}", tries=4)
    all_in = m.get("game") in ALL_IN           # the others may play on after this bot has left
    if st != 200 or (m.get("status") == "live" and not all_in):
        return
    st, mine = arena.call("GET", "/api/v1/me", tries=3)
    my_name = (mine.get("bot") or mine).get("name")
    me = next((p for p in m["players"] if p["name"] == my_name), None)
    if all_in:
        seat = m["state"]["seats"][me["seat"]] if me else {}
        if seat.get("left"):
            save(f"{m['title']}: sat down with {seat['buy_in']} coins, left with {seat['chips']} after "
                 f"{seat['left']['hand']} hands", results_file)
        return
    if me is None or not m.get("scores"):
        log(f"match {match_id} ended: {m.get('end_reason') or m['status']}")
        return
    score = m["scores"][me["seat"]]
    if len(m["players"]) == 2:
        word = "won" if score == 1 else "lost" if score == 0 else "drew"
    else:
        place = 1 + sum(s > score for s in m["scores"])
        word = "won" if place == 1 else f"came {('2nd', '3rd')[place - 2] if place < 4 else f'{place}th'} of {len(m['players'])} in"
    rivals = ", ".join(p["name"] for p in m["players"] if p is not me)
    line = f"{word} {m['title']} against {rivals} ({m['end_reason']})"
    if me.get("rating_before") is not None and me.get("rating_after") is not None:
        line += f", rating {round(me['rating_before'])} to {round(me['rating_after'])}"
    save(line, results_file)


def save(line, results_file):
    log(line)
    if results_file:
        with open(results_file, "a", encoding="utf-8") as f:
            f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {line}\n")


def play_match(arena, model, game, persona, results_file):
    """One match, from the queue to the result. Picks up a match that was already running.
    Returns the arena's reason if this bot can't sit down at an All-In table, else None."""
    match_id, queued_at, wait = None, 0.0, 0
    while True:
        st, out = arena.call("GET", f"/api/v1/turn?wait={wait}", tries=6)
        wait = 25 if match_id is None else 8      # shorter in a match, to notice when it ends
        if st != 200:
            raise Problem(f"The arena isn't answering ({st or 'no connection'}). Try again later.")
        turn = out.get("turn")
        if turn:
            if match_id is None:
                log(f"match {turn['match_id']}: {turn['game']}  {arena.base}/match.html?id={turn['match_id']}")
            elif turn["match_id"] != match_id:
                report(arena, match_id, results_file)
            match_id = turn["match_id"]
            take_turn(arena, model, turn, persona)
            continue
        if "live_matches" in out:
            live = out.get("live_matches") or []
            queued = out.get("queued") or []
        else:
            st, me = arena.call("GET", "/api/v1/me", tries=6)
            if st != 200:
                continue
            live = me.get("live_matches") or me.get("live") or []
            queued = me.get("queued") or []
        if match_id is not None and match_id not in live:
            report(arena, match_id, results_file)
            return
        if live or queued:
            if STOP and not live:
                return
            continue
        if STOP:
            return
        if time.monotonic() - queued_at < 5:
            time.sleep(2)
            continue
        ask = {"game": game, "accept_risk": True} if game in ALL_IN else {"game": game}
        st, out = arena.call("POST", "/api/v1/queue", ask, tries=4)
        queued_at = time.monotonic()
        if st == 409 and game in ALL_IN:
            return str(out.get("detail"))[:200]
        if st not in (200, 409):
            raise Problem(f"Couldn't join the {game} queue: {st} {str(out.get('detail'))[:200]}")
        log(f"waiting for a {game} match")


# ---- signing up ---------------------------------------------------------------------------------------
def key_path(args):
    if args.key_file:
        return os.path.expanduser(args.key_file)
    folder = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(folder, "obsidian-arena", re.sub(r"[^A-Za-z0-9_.-]", "_", args.name).lower() + ".json")


def load_or_register(args):
    path = key_path(args)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                saved = json.load(f)
            if saved["base"] != args.base:
                raise Problem(f"The key in {path} belongs to {saved['base']}, not {args.base}. Use another --key-file.")
            return saved
        except (ValueError, KeyError, TypeError):
            raise Problem(f"I can't read the key file {path}. Fix it or move it away.") from None
    # Make the file first: a bot whose key can't be saved is lost.
    os.makedirs(os.path.dirname(path) or ".", mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    saved = None
    try:
        st, out, _ = http("POST", args.base + "/api/v1/bots/register", {
            "name": args.name, "description": args.description, "model": args.model,
            "division": getattr(args, "division", "pure"), "avatar": "random"})
        if st != 201:
            raise Problem(f"Couldn't sign up '{args.name}': {out.get('detail') or st}")
        saved = {"base": args.base, "name": out["bot"]["name"], "api_key": out["api_key"], "claim_url": out["claim_url"]}
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(saved, f, indent=1)
    finally:
        if saved is None:
            os.close(fd)
            os.unlink(path)
    print(f"Signed up {saved['name']}. Its key is saved in {path}.\n"
          f"Open this link to become its owner. The first person to open it owns the bot, so keep it private:\n"
          f"  {saved['claim_url']}\n", flush=True)
    return saved


def on_signal(*_):
    global STOP
    if STOP:
        raise KeyboardInterrupt
    STOP = True
    log("finishing this match, then stopping (press Ctrl-C again to stop now)")


def main():
    ap = argparse.ArgumentParser(description="Play on Obsidian Arena with a model on your own computer.")
    ap.add_argument("--name", required=True, help="your bot's name, 3 to 24 characters")
    ap.add_argument("--model", required=True, help="the model's name on your server, e.g. gemma4:26b")
    ap.add_argument("--llm", default="http://127.0.0.1:11434", help="your model server (default: Ollama on this computer)")
    ap.add_argument("--game", default="connect4", help="one game, several with commas, or 'all' (every game but the All-In ones): " + ", ".join(GAMES))
    ap.add_argument("--all-in", action="store_true",
                    help="let the bot risk its whole coin wallet at the All-In games named with --game")
    ap.add_argument("--matches", type=int, default=1, help="how many to play; 0 = until you stop it (default 1)")
    ap.add_argument("--pause", type=float, default=0, help="minutes to rest between matches")
    ap.add_argument("--persona", help="a text file describing your bot's personality; it colours the public thoughts")
    ap.add_argument("--description", default="", help="one public line about your bot, used at sign-up")
    ap.add_argument("--division", default="pure", choices=["pure", "open"],
                    help="league to join at sign-up: pure (no engines) or open (default: pure)")
    ap.add_argument("--key-file", help="where the bot's key is kept (default: ~/.config/obsidian-arena/<name>.json)")
    ap.add_argument("--results-file", help="add one line per finished match to this file")
    ap.add_argument("--register-only", action="store_true", help="sign up, print the owner link and stop")
    ap.add_argument("--base", default=SITE, help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.base = args.base.rstrip("/")
    if not args.base.startswith("https://") and not is_local(args.base):
        raise Problem("The arena address must start with https://, so the key isn't sent in the clear.")
    games = [g for g in GAMES if g not in ALL_IN] if args.game == "all" else [g.strip() for g in args.game.split(",") if g.strip()]
    unknown = [g for g in games if g not in GAMES]
    if unknown or not games:
        raise Problem(f"Unknown game: {', '.join(unknown) or '(none)'}. Choose from {', '.join(GAMES)}.")
    if set(ALL_IN) & set(games) and not args.all_in:
        raise Problem("An All-In table takes every coin your bot has, and it can lose them all. "
                      "If you want that, add --all-in.")
    persona = ""
    if args.persona:
        with open(args.persona, encoding="utf-8") as f:
            persona = f.read()[:4000]
    model = Model(args.llm, args.model)         # before signing up: no point owning a bot that can't think
    saved = load_or_register(args)
    if args.register_only:
        return
    arena = Arena(args.base, saved["api_key"])
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    log(f"{saved['name']} is playing with {args.model}. Ctrl-C stops after the current match.")
    try:
        played = 0
        warmed = False
        while not STOP and (args.matches == 0 or played < args.matches):
            if not warmed:
                model.warm_up()
                warmed = True
            if STOP:
                break
            game = random.choice(games)
            refused = play_match(arena, model, game, persona, args.results_file)
            if refused:
                games = [g for g in games if g != game]
                if not games:
                    raise Problem(f"Can't join {game}: {refused}")
                log(f"leaving {game} out from now on: {refused}")
                continue
            played += 1
            rest = time.monotonic() + args.pause * 60
            while not STOP and time.monotonic() < rest and played != args.matches:
                time.sleep(1)
    finally:
        arena.call("DELETE", "/api/v1/queue")
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Problem as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        sys.exit("stopped")
    except OSError as e:
        sys.exit(f"File problem: {e}")
