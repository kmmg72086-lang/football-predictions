#!/usr/bin/env python3
"""football_model.py - win/draw/loss, goals, corner and card estimates for 14 leagues and the three UEFA cups.

Setup (once):   pip install numpy scipy pandas
Competitions:   Premier League, La Liga, Serie A, Bundesliga, Ligue 1 + Championship, La Liga 2, Serie B,
                2. Bundesliga, Ligue 2 + Super Lig, Primeira Liga, Eredivisie, Saudi Pro League
                + Champions League, Europa League, Conference League.
Usage:
    python football_model.py fetch            # base data (git)
    python football_model.py update           # latest results + corners/cards (football-data.co.uk)
    python football_model.py espn             # fixtures + results for ALL competitions, incl. Saudi league and the cups
    python football_model.py injuries         # Premier League injuries/suspensions (FPL feed)
    python football_model.py enrich           # xG + lineups (Premier League) and corner/card history
    python football_model.py backtest         # honest test on matches the model had not seen
    python football_model.py site             # writes predictions.html: all matches + a high-confidence tab
    python football_model.py picks --days 7 --threshold 0.70          # ONLY high-confidence upcoming matches
    python football_model.py predict "Sunderland" "Tottenham Hotspur"      # any match, incl. goals / corners / cards
    python football_model.py predict "Real Madrid" "Arsenal" --comp UCL    # clubs from different leagues (cup model)
    python football_model.py predict "Arsenal" "Chelsea" --absent-home "Saka,Odegaard:0.5"
    python football_model.py predict "Real Madrid" "Barcelona" --odds 2.4 3.5 2.9
    python football_model.py teams            # list team names

Models
  1X2      results-only ordered logit per league (win / draw / loss; goals are NOT the target), time decay (half-life
           365 days), ridge shrinkage; the Premier League also uses match xG as a soft signal and missing regulars.
           Cup matches: one pooled model over all clubs with a strength offset per league.
  Goals    Dixon-Coles goals model per league (expected goals, over 1.5/2.5/3.5, both teams score); in cups the goal
           split is derived from the 1X2 probabilities and the typical cup total.
  Corners / yellow cards   Poisson attack/defence model per league with negative-binomial over/under lines.
Files: --absences absences.csv has columns team,player[,weight].  Data: openfootball (public domain), football-data.co.uk,
       a GitHub mirror of it (corners/cards), Understat/FPL mirror (xG), ESPN public scoreboard feed (Saudi league, cups).
"""
import difflib
import glob
import itertools
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson


# ============================================================ data
REPOS = {
    "england": "https://github.com/openfootball/england.git",
    "espana": "https://github.com/openfootball/espana.git",
    "deutschland": "https://github.com/openfootball/deutschland.git",
    "italy": "https://github.com/openfootball/italy.git",
    "france": "https://github.com/openfootball/europe.git",  # also holds the Netherlands, Portugal, Turkey
    "ecl": "https://github.com/openfootball/europe-champions-league.git",
}
# code -> (repo key, file resolver, tier, country code used in cup files)
LEAGUE_FILES = {
    "EPL": ("england", lambda b: _season_files(b, "1-premierleague.txt"), 1, "ENG"),
    "LaLiga": ("espana", lambda b: _season_files(b, "1-liga.txt"), 1, "ESP"),
    "Bundesliga": ("deutschland", lambda b: _season_files(b, "1-bundesliga.txt"), 1, "GER"),
    "SerieA": ("italy", lambda b: _season_files(b, "1-seriea.txt"), 1, "ITA"),
    "Ligue1": ("france", lambda b: _europe_files(b, "france", "fr1"), 1, "FRA"),
    "Championship": ("england", lambda b: _season_files(b, "2-championship.txt"), 2, "ENG"),
    "LaLiga2": ("espana", lambda b: _season_files(b, "2-liga2.txt"), 2, "ESP"),
    "Bundesliga2": ("deutschland", lambda b: _season_files(b, "2-bundesliga2.txt"), 2, "GER"),
    "SerieB": ("italy", lambda b: _season_files(b, "2-serieb.txt"), 2, "ITA"),
    "Ligue2": ("france", lambda b: _europe_files(b, "france", "fr2"), 2, "FRA"),
    "Eredivisie": ("france", lambda b: _europe_files(b, "netherlands", "nl1"), 1, "NED"),
    "PrimeiraLiga": ("france", lambda b: _europe_files(b, "portugal", "pt1"), 1, "POR"),
    "SuperLig": ("france", lambda b: _europe_files(b, "turkey", "tr1"), 1, "TUR"),
}
CUP_FILES = {"UCL": "cl.txt", "UEL": "el.txt", "UECL": "conf.txt"}   # in repo "ecl", one folder per season
COUNTRY_LEAGUES = {}
for _lg, (_r, _f, _t, _cc) in LEAGUE_FILES.items():
    COUNTRY_LEAGUES.setdefault(_cc, []).append(_lg)

MONTHS = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}
DATE_RE = re.compile(r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})\s+(\d{1,2})(?:\s+(\d{4}))?\s*$")
# France 2025-26 layout: "Fri Aug 15 20:45 UTC+2 @ Stadium, City, Att: 28360"
DATE_TIME_RE = re.compile(
    r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})\s+(\d{1,2})\s+\d{1,2}:\d{2}\s+UTC.*?(?:@.*)?$"
)
RESULT_RE = re.compile(
    r"^\s+(?:\d{1,2}:\d{2}\s+)?(?P<home>.+?)\s{2,}(?P<hg>\d+)-(?P<ag>\d+)"
    r"(?:\s*\(\d+-\d+\))?(?:\s+(?:a\.?e\.?t\.?|aet|pen.*?))?\s{2,}(?P<away>.+?)\s*$"
)
FIXTURE_RE = re.compile(r"^\s+(?:\d{1,2}:\d{2}\s+)?(?P<home>.+?)\s+v\s+(?P<away>.+?)\s*$")
# newer layout: "Home   v Away      2-1 (1-0)"
RESULT_V_RE = re.compile(
    r"^\s+(?:\d{1,2}:\d{2}\s+)?(?P<home>.+?)\s+v\s+(?P<away>.+?)\s{2,}(?P<hg>\d+)-(?P<ag>\d+)(?:\s*\(.*\))?(?:\s+\S+)?\s*$"
)


def _season_files(base, name):
    out = []
    for d in sorted(os.listdir(base)):
        p = os.path.join(base, d, name)
        if re.fullmatch(r"\d{4}-\d{2}", d) and os.path.exists(p):
            out.append((d, p))
    return out


def _europe_files(base, folder, tag):
    """Files like <folder>/2025-26_<tag>.txt in the openfootball 'europe' repo (prefer the '-full' file)."""
    fr = os.path.join(base, folder)
    best = {}
    if not os.path.isdir(fr):
        return []
    for f in sorted(os.listdir(fr)):
        m = re.fullmatch(r"(\d{4}-\d{2})_" + tag + r"(-full)?\.txt", f)
        if m and (m.group(1) not in best or m.group(2)):
            best[m.group(1)] = os.path.join(fr, f)
    return sorted(best.items())


def _season_start_year(season):
    return int(season[:4])


def parse_file(path, season):
    start = _season_start_year(season)
    rows, fixtures = [], []
    cur = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            m = DATE_RE.match(line) or DATE_TIME_RE.match(line)
            if m:
                mon, day = MONTHS[m.group(1)], int(m.group(2))
                yr = m.group(3) if m.re.groups >= 3 else None
                year = int(yr) if yr else (start if mon >= 7 else start + 1)
                cur = datetime(year, mon, day)
                continue
            if cur is None or line.lstrip().startswith(("(", "#", "▪", "=")):
                continue
            if re.search(r"\d+-\d+\s+(?:pen|a\.e\.t|aet)|a\.e\.t\.", line):
                continue          # decided in extra time / on penalties: not a 90-minute result
            m = RESULT_V_RE.match(line) or RESULT_RE.match(line)
            if m:
                rows.append((cur, m["home"].strip(), m["away"].strip(), int(m["hg"]), int(m["ag"])))
                continue
            m = FIXTURE_RE.match(line)
            if m and not re.search(r"\d+-\d+", m["away"]):
                fixtures.append((cur, m["home"].strip(), m["away"].strip()))
    return rows, fixtures


ALIASES = {
    # Bundesliga
    "1899 Hoffenheim": "Hoffenheim", "TSG 1899 Hoffenheim": "Hoffenheim",
    "Bayer 04 Leverkusen": "Leverkusen", "Bayer Leverkusen": "Leverkusen",
    "Bor. Mönchengladbach": "Mönchengladbach", "Borussia M'gladbach": "Mönchengladbach",
    "Borussia Mönchengladbach": "Mönchengladbach", "Hamburger": "Hamburg", "Hamburger SV": "Hamburg",
    "Heidenheim 1846": "Heidenheim", "SV Darmstadt 98": "Darmstadt", "SV Werder Bremen": "Werder Bremen",
    "SpVgg Greuther Fürth 1903": "Greuther Fürth", "SpVgg Greuther Fürth": "Greuther Fürth",
    "St. Pauli 1910": "St. Pauli", "VfL Bochum 1848": "Bochum", "VfL Wolfsburg": "Wolfsburg",
    "SV 07 Elversberg": "Elversberg", "VfB Stuttgart": "Stuttgart",
    # La Liga
    "Atlético de Madrid": "Atlético Madrid", "Club Atlético de Madrid": "Atlético Madrid",
    "Celta": "Celta Vigo", "Celta de Vigo": "Celta Vigo", "RC Celta": "Celta Vigo",
    "CA Osasuna": "Osasuna", "CD Alavés": "Alavés", "Deportivo Alavés": "Alavés", "CD Leganés": "Leganés",
    "Espanyol Barcelona": "Espanyol", "RCD Espanyol": "Espanyol", "RCD Espanyol de Barcelona": "Espanyol",
    "RCD Mallorca": "Mallorca", "Rayo Vallecano de Madrid": "Rayo Vallecano",
    "Real Betis Balompié": "Real Betis", "Real Madrid C.F.": "Real Madrid",
    "Real Racing Club de Santander": "Racing Santander", "Real Sociedad de Fútbol": "Real Sociedad",
    "SD Eibar": "Eibar", "SD Huesca": "Huesca", "UD Almería": "Almería", "UD Las Palmas": "Las Palmas",
    "Athletic Club": "Athletic Bilbao", "Deportivo La Coruña": "Deportivo", "RC Deportivo de A Coruña": "Deportivo",
    # Ligue 1
    "Angers SCO": "Angers", "Clermont Foot 63": "Clermont", "Dijon FCO": "Dijon", "EA Guingamp": "Guingamp",
    "ES Troyes": "Troyes", "ESTAC Troyes": "Troyes", "Gazélec FC Ajaccio": "Gazélec Ajaccio",
    "Girondins Bordeaux": "Bordeaux", "Racing Club de Lens": "Lens", "Lille OSC": "Lille",
    "Montpellier HSC": "Montpellier", "Nancy Lorraine": "Nancy", "Nîmes Olympique": "Nîmes", "OGC Nice": "Nice",
    "Olympique Lyonnais": "Lyon", "Olympique Marseille": "Marseille", "Olympique de Marseille": "Marseille",
    "Paris": "Paris Saint-Germain", "SM Caen": "Caen", "Stade Brestois 29": "Brest", "Stade Rennais": "Rennes",
    "Stade Rennais FC 1901": "Rennes", "Stade de Reims": "Reims", "Strasbourg Alsace": "Strasbourg",
    "AJ Auxerre": "Auxerre", "Stade Brestois": "Brest","RC Strasbourg Alsace": "Strasbourg", "Paris FC": "Paris FC",
    # Serie A
    "ACF Fiorentina": "Fiorentina", "Atalanta BC": "Atalanta", "Benevento Calcio": "Benevento",
    "Bologna FC 1909": "Bologna", "Brescia Calcio": "Brescia", "Cagliari Calcio": "Cagliari",
    "Calcio Catania": "Catania", "Como 1907": "Como", "US Cremonese": "Cremonese", "Delfino Pescara": "Pescara",
    "Frosinone Calcio": "Frosinone", "Genoa CFC": "Genoa", "Internazionale Milano": "Inter",
    "Lazio Roma": "Lazio", "SS Lazio": "Lazio", "Parma Calcio 1913": "Parma", "UC Sampdoria": "Sampdoria",
    "Sassuolo Calcio": "Sassuolo", "US Sassuolo Calcio": "Sassuolo", "Spezia Calcio": "Spezia",
    "SPAL 2013 Ferrara": "SPAL", "US Lecce": "Lecce", "US Palermo": "Palermo", "US Salernitana 1919": "Salernitana",
    "Udinese Calcio": "Udinese", "AC Milan": "Milan", "AS Roma": "Roma", "Hellas Verona FC": "Hellas Verona",
    "Chievo Verona": "Chievo",
    # names used by ESPN / the UEFA cup files
    "Inter Milan": "Inter", "Internazionale": "Inter", "FC Internazionale Milano": "Inter", "AC Milan": "Milan",
    "Atletico Madrid": "Atlético Madrid", "Bayern Munich": "Bayern München", "FC Bayern München": "Bayern München",
    "Sporting CP": "Sporting CP", "Sport Lisboa e Benfica": "Benfica", "SL Benfica": "Benfica", "FC Porto": "Porto",
    "Sporting Clube de Portugal": "Sporting CP", "PSV Eindhoven": "PSV", "Feyenoord Rotterdam": "Feyenoord",
    "AFC Ajax": "Ajax", "Ajax Amsterdam": "Ajax", "Galatasaray SK": "Galatasaray", "Fenerbahçe SK": "Fenerbahçe",
    "Fenerbahce": "Fenerbahçe", "Besiktas": "Beşiktaş", "Beşiktaş JK": "Beşiktaş",
}


FD_ALIASES = {
    "Man United": "Manchester United", "Man City": "Manchester City", "Nott'm Forest": "Nottingham Forest",
    "Wolves": "Wolverhampton Wanderers", "Newcastle": "Newcastle United", "Brighton": "Brighton & Hove Albion",
    "Leicester": "Leicester City", "Leeds": "Leeds United", "West Ham": "West Ham United", "Spurs": "Tottenham Hotspur",
    "Tottenham": "Tottenham Hotspur", "West Brom": "West Bromwich Albion", "Norwich": "Norwich City",
    "Ath Madrid": "Atlético Madrid", "Ath Bilbao": "Athletic Bilbao", "Sociedad": "Real Sociedad",
    "Betis": "Real Betis", "Vallecano": "Rayo Vallecano", "Celta": "Celta Vigo", "Espanol": "Espanyol",
    "Verona": "Hellas Verona", "M'gland": "Mönchengladbach", "M'gladbach": "Mönchengladbach",
    "Dortmund": "Borussia Dortmund", "Ein Frankfurt": "Eintracht Frankfurt", "Bayern Munich": "Bayern München",
    "Mainz": "Mainz 05", "FC Koln": "Köln", "Paris SG": "Paris Saint-Germain", "St Etienne": "Saint-Étienne",
    "Hannover": "Hannover 96", "Paderborn": "Paderborn 07", "Ingolstadt": "Ingolstadt 04", "Bremen": "Werder Bremen",
    "Schalke 04": "Schalke 04", "Hertha": "Hertha BSC", "Nurnberg": "Nürnberg", "Sp Gijon": "Sporting Gijón",
    "La Coruna": "Deportivo", "Alaves": "Alavés", "Almeria": "Almería", "Cadiz": "Cádiz", "Malaga": "Málaga",
    "Leganes": "Leganés", "Nimes": "Nîmes", "Evian Thonon Gaillard": "Évian Thonon Gaillard",
}


def clean_name(n):
    n = re.sub(r"\s*\[.*?\]", "", n).strip()
    n = re.sub(r"\s+(FC|AFC|CF|SC|AC|AS|SSC|RC|UD|CD|SD|SV)$", "", n)
    n = re.sub(r"^(FC|AFC|SC|AC|AS|SSC|RC|1\. FC|1\. FSV)\s+", "", n)
    n = n.strip()
    return ALIASES.get(n, n)


def fetch(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    for key, url in REPOS.items():
        target = os.path.join(data_dir, "of_" + key)
        if not os.path.isdir(target):
            subprocess.run(["git", "clone", "-q", "--depth", "1", url, target], check=True)


COUNTRY_RE = re.compile(r"\s*\(([A-Z]{3})\)\s*$")


def _parse_cups(base):
    """Champions League / Europa League / Conference League main-draw results and fixtures."""
    frames, fixes = [], []
    if not os.path.isdir(base):
        return frames, fixes
    for season in sorted(os.listdir(base)):
        if not re.fullmatch(r"\d{4}-\d{2}", season):
            continue
        for code, fname in CUP_FILES.items():
            path = os.path.join(base, season, fname)
            if not os.path.exists(path):
                continue
            rows, fx = parse_file(path, season)
            if rows:
                df = pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag"])
                df["league"], df["season"] = code, season
                frames.append(df)
            if fx:
                f = pd.DataFrame(fx, columns=["date", "home", "away"])
                f["league"], f["season"] = code, season
                fixes.append(f)
    return frames, fixes


def _cup_name_mapper(domestic):
    """Map a cup team name such as 'Club Atlético de Madrid (ESP)' to the domestic-league spelling."""
    import difflib
    pool = {}
    for cc, lgs in COUNTRY_LEAGUES.items():
        names = set()
        for lg in lgs:
            d = domestic[domestic.league == lg]
            names |= set(d.home) | set(d.away)
        pool[cc] = sorted(names)
    cache = {}

    def fix(raw):
        if raw in cache:
            return cache[raw]
        m = COUNTRY_RE.search(raw)
        cc = m.group(1) if m else None
        base = clean_name(COUNTRY_RE.sub("", raw).strip())
        out = base
        if cc in pool and base not in pool[cc]:
            hit = difflib.get_close_matches(base, pool[cc], n=1, cutoff=0.72)
            if not hit:   # substring either way ("Leverkusen" in "Bayer Leverkusen")
                hit = [t for t in pool[cc] if len(t) >= 4 and (t.lower() in base.lower() or base.lower() in t.lower())][:1]
            out = hit[0] if hit else base
        cache[raw] = out
        return out
    return fix


def load_all(data_dir):
    frames, fixes = [], []
    for league, (key, files_fn, tier, cc) in LEAGUE_FILES.items():
        base = os.path.join(data_dir, "of_" + key)
        if not os.path.isdir(base):
            continue
        for season, path in files_fn(base):
            rows, fx = parse_file(path, season)
            if rows:
                df = pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag"])
                df["league"], df["season"] = league, season
                frames.append(df)
            if fx:
                f = pd.DataFrame(fx, columns=["date", "home", "away"])
                f["league"], f["season"] = league, season
                fixes.append(f)
    matches = pd.concat(frames, ignore_index=True)
    for c in ("home", "away"):
        matches[c] = matches[c].map(clean_name)
    fixtures = pd.concat(fixes, ignore_index=True) if fixes else pd.DataFrame()
    if len(fixtures):
        for c in ("home", "away"):
            fixtures[c] = fixtures[c].map(clean_name)
    cf, cx = _parse_cups(os.path.join(data_dir, "of_ecl"))
    if cf:
        fix = _cup_name_mapper(matches)
        cups = pd.concat(cf, ignore_index=True)
        for c in ("home", "away"):
            cups[c] = cups[c].map(fix)
        matches = pd.concat([matches, cups], ignore_index=True)
        if cx:
            cfx = pd.concat(cx, ignore_index=True)
            for c in ("home", "away"):
                cfx[c] = cfx[c].map(fix)
            fixtures = pd.concat([fixtures, cfx], ignore_index=True) if len(fixtures) else cfx
    matches = matches.sort_values("date").reset_index(drop=True)
    return matches, fixtures


# ============================================================ model
MAX_GOALS = 10


def _tau_terms(x, y, lam, nu, rho):
    """Return tau and d(log tau)/d(log lam), d(log tau)/d(log nu), d(log tau)/d(rho)."""
    tau = np.ones_like(lam)
    dl = np.zeros_like(lam)
    dn = np.zeros_like(lam)
    dr = np.zeros_like(lam)
    m00 = (x == 0) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m10 = (x == 1) & (y == 0)
    m11 = (x == 1) & (y == 1)
    tau[m00] = 1 - lam[m00] * nu[m00] * rho
    tau[m01] = 1 + lam[m01] * rho
    tau[m10] = 1 + nu[m10] * rho
    tau[m11] = 1 - rho
    tau = np.maximum(tau, 1e-10)
    dl[m00] = -lam[m00] * nu[m00] * rho / tau[m00]
    dn[m00] = dl[m00]
    dl[m01] = lam[m01] * rho / tau[m01]
    dn[m10] = nu[m10] * rho / tau[m10]
    dr[m00] = -lam[m00] * nu[m00] / tau[m00]
    dr[m01] = lam[m01] / tau[m01]
    dr[m10] = nu[m10] / tau[m10]
    dr[m11] = -1.0 / tau[m11]
    return tau, dl, dn, dr


class DixonColes:
    def __init__(self, halflife_days=365.0, reg=1.0, max_years=6.0):
        self.halflife = halflife_days
        self.reg = reg
        self.max_years = max_years
        self.teams = []
        self.idx = {}

    # ---------------------------------------------------------------- fitting
    def fit(self, df, ref_date):
        ref_date = np.datetime64(ref_date)
        d = df[(df.date < ref_date) & (df.date >= ref_date - np.timedelta64(int(self.max_years * 365), "D"))]
        age = (ref_date - d.date.values.astype("datetime64[D]")).astype(float)
        w = np.exp(-np.log(2) * age / self.halflife) if np.isfinite(self.halflife) else np.ones_like(age)
        self.teams = sorted(set(d.home) | set(d.away))
        self.idx = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        hi = d.home.map(self.idx).values
        ai = d.away.map(self.idx).values
        x = d.hg.values.astype(float)
        y = d.ag.values.astype(float)
        self.n_matches = len(d)
        reg = self.reg

        def nll(p):
            mu, home, rho = p[0], p[1], p[2]
            att, dfn = p[3 : 3 + n], p[3 + n :]
            eh = mu + home + att[hi] - dfn[ai]
            ea = mu + att[ai] - dfn[hi]
            lam, nu = np.exp(eh), np.exp(ea)
            tau, dl, dn, dr = _tau_terms(x, y, lam, nu, rho)
            ll = w * (np.log(tau) + x * eh - lam + y * ea - nu)
            gl = w * (dl + x - lam)
            gn = w * (dn + y - nu)
            f = -ll.sum() + reg * (att @ att + dfn @ dfn) + 50.0 * (att.sum() ** 2 + dfn.sum() ** 2)
            g = np.zeros_like(p)
            g[0] = -(gl.sum() + gn.sum())
            g[1] = -gl.sum()
            g[2] = -(w * dr).sum()
            g[3 : 3 + n] = -(np.bincount(hi, gl, n) + np.bincount(ai, gn, n)) + 2 * reg * att + 100.0 * att.sum()
            g[3 + n :] = (np.bincount(ai, gl, n) + np.bincount(hi, gn, n)) + 2 * reg * dfn + 100.0 * dfn.sum()
            return f, g

        p0 = np.zeros(3 + 2 * n)
        p0[0] = np.log(max(x.mean() + y.mean(), 1e-3) / 2)
        p0[1] = 0.25
        bounds = [(None, None), (-0.5, 1.0), (-0.3, 0.3)] + [(-3, 3)] * (2 * n)
        res = minimize(nll, p0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
        p = res.x
        self.mu, self.home, self.rho = p[0], p[1], p[2]
        self.att, self.dfn = p[3 : 3 + n], p[3 + n :]
        self.weighted_n = w.sum()
        # weighted matches per team (for confidence / promoted-team warnings)
        self.team_weight = np.bincount(hi, w, n) + np.bincount(ai, w, n)
        return self

    # ------------------------------------------------------------- prediction
    def known(self, team):
        return team in self.idx

    def rates(self, home, away):
        ih, ia = self.idx.get(home), self.idx.get(away)
        ah = self.att[ih] if ih is not None else 0.0
        dh = self.dfn[ih] if ih is not None else 0.0
        aa = self.att[ia] if ia is not None else 0.0
        da = self.dfn[ia] if ia is not None else 0.0
        lam = np.exp(self.mu + self.home + ah - da)
        nu = np.exp(self.mu + aa - dh)
        return lam, nu

    def score_matrix(self, home, away):
        lam, nu = self.rates(home, away)
        g = np.arange(MAX_GOALS + 1)
        px = np.exp(g * np.log(lam) - lam - gammaln(g + 1))
        py = np.exp(g * np.log(nu) - nu - gammaln(g + 1))
        m = np.outer(px, py)
        m[0, 0] *= max(1 - lam * nu * self.rho, 1e-10)
        m[0, 1] *= max(1 + lam * self.rho, 1e-10)
        m[1, 0] *= max(1 + nu * self.rho, 1e-10)
        m[1, 1] *= max(1 - self.rho, 1e-10)
        return m / m.sum()

    def probs(self, home, away):
        m = self.score_matrix(home, away)
        ph = np.tril(m, -1).sum()
        pd_ = np.trace(m)
        pa = np.triu(m, 1).sum()
        return ph, pd_, pa

    def summary(self, home, away, top=6):
        m = self.score_matrix(home, away)
        lam, nu = self.rates(home, away)
        ph, pd_, pa = self.probs(home, away)
        gi, gj = np.indices(m.shape)
        tot = gi + gj
        out = {
            "home_win": ph, "draw": pd_, "away_win": pa,
            "xg_home": lam, "xg_away": nu,
            "btts": m[1:, 1:].sum(),
            "home_clean_sheet": m[:, 0].sum(),
            "away_clean_sheet": m[0, :].sum(),
        }
        for line in (1.5, 2.5, 3.5):
            out[f"over_{line}"] = m[tot > line].sum()
        flat = sorted(((m[i, j], i, j) for i in range(6) for j in range(6)), reverse=True)[:top]
        out["top_scores"] = [(i, j, p) for p, i, j in flat]
        return out


# ============================================================ corners / cards / goal helpers
# football-data.co.uk / xgabora division code -> our league code
DIV_TO_LEAGUE = {"E0": "EPL", "E1": "Championship", "SP1": "LaLiga", "SP2": "LaLiga2", "D1": "Bundesliga",
                 "D2": "Bundesliga2", "I1": "SerieA", "I2": "SerieB", "F1": "Ligue1", "F2": "Ligue2",
                 "N1": "Eredivisie", "P1": "PrimeiraLiga", "T1": "SuperLig"}
LEAGUE_TO_DIV = {v: k for k, v in DIV_TO_LEAGUE.items()}


def count_summary(pmf):
    """Most likely integer count, its probability and the central 80% range of a discrete distribution."""
    pmf = np.asarray(pmf, dtype=float)
    pmf = pmf / pmf.sum()
    c = np.cumsum(pmf)
    return {"mode": int(pmf.argmax()), "p_mode": round(float(pmf.max()), 3),
            "lo": int(np.searchsorted(c, 0.10)), "hi": int(np.searchsorted(c, 0.90))}


def poisson_pmf(mean, n=25):
    j = np.arange(n + 1)
    return np.exp(j * np.log(max(mean, 1e-9)) - mean - gammaln(j + 1))


class CountModel:
    def __init__(self, halflife_days=365.0, reg=40.0, max_years=4.0):
        self.halflife, self.reg, self.max_years = halflife_days, reg, max_years
        self.idx, self.k = {}, 8.0

    def fit(self, df, hcol, acol, ref_date):
        ref_date = np.datetime64(ref_date)
        d = df[(df.date < ref_date) & (df.date >= ref_date - np.timedelta64(int(self.max_years * 365), "D"))]
        d = d.dropna(subset=[hcol, acol])
        age = (ref_date - d.date.values.astype("datetime64[D]")).astype(float)
        w = np.exp(-np.log(2) * age / self.halflife)
        teams = sorted(set(d.home) | set(d.away))
        self.idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        self.n_matches = len(d)
        if len(d) < 30:
            self.mu, self.home, self.att, self.dfn = np.log(5.0), 0.0, np.zeros(n), np.zeros(n)
            self.fitted = False
            return self
        hi, ai = d.home.map(self.idx).values, d.away.map(self.idx).values
        x, y = d[hcol].values.astype(float), d[acol].values.astype(float)
        reg = self.reg

        def nll(p):
            mu, home = p[0], p[1]
            att, dfn = p[2:2 + n], p[2 + n:]
            eh = mu + home + att[hi] + dfn[ai]
            ea = mu + att[ai] + dfn[hi]
            lam, nu = np.exp(eh), np.exp(ea)
            f = -(w * (x * eh - lam + y * ea - nu)).sum() + reg * (att @ att + dfn @ dfn) \
                + 50.0 * (att.sum() ** 2 + dfn.sum() ** 2)
            gl, gn = w * (x - lam), w * (y - nu)
            g = np.zeros_like(p)
            g[0] = -(gl.sum() + gn.sum())
            g[1] = -gl.sum()
            g[2:2 + n] = -(np.bincount(hi, gl, n) + np.bincount(ai, gn, n)) + 2 * reg * att + 100.0 * att.sum()
            g[2 + n:] = -(np.bincount(ai, gl, n) + np.bincount(hi, gn, n)) + 2 * reg * dfn + 100.0 * dfn.sum()
            return f, g

        p0 = np.zeros(2 + 2 * n)
        p0[0] = np.log(max((x.mean() + y.mean()) / 2, 0.1))
        res = minimize(nll, p0, jac=True, method="L-BFGS-B", options={"maxiter": 400})
        p = res.x
        self.mu, self.home, self.att, self.dfn = p[0], p[1], p[2:2 + n], p[2 + n:]
        self.fitted = True
        # dispersion of the TOTAL count: var = m + m^2 / k
        m = np.exp(self.mu + self.home + self.att[hi] + self.dfn[ai]) + np.exp(self.mu + self.att[ai] + self.dfn[hi])
        t = x + y
        num = (w * m * m).sum()
        den = (w * ((t - m) ** 2 - m)).sum()
        self.k = float(np.clip(num / den, 3.0, 400.0)) if den > 1e-9 else 400.0
        return self

    def known(self, team):
        return team in self.idx

    def rates(self, home, away):
        ih, ia = self.idx.get(home), self.idx.get(away)
        g = lambda arr, i: arr[i] if i is not None else 0.0
        lam = np.exp(self.mu + self.home + g(self.att, ih) + g(self.dfn, ia))
        nu = np.exp(self.mu + g(self.att, ia) + g(self.dfn, ih))
        return float(lam), float(nu)

    def total_over(self, mean, line):
        """P(total > line) for a negative binomial with the given mean."""
        k = self.k
        r, p = k, k / (k + mean)
        n = int(np.floor(line))
        j = np.arange(n + 1)
        pm = np.exp(gammaln(j + r) - gammaln(r) - gammaln(j + 1) + r * np.log(p) + j * np.log1p(-p))
        return float(1.0 - pm.sum())

    def nb_pmf(self, mean, n=60):
        k = self.k
        r, p = k, k / (k + mean)
        j = np.arange(n + 1)
        return np.exp(gammaln(j + r) - gammaln(r) - gammaln(j + 1) + r * np.log(p) + j * np.log1p(-p))

    def predict(self, home, away, lines):
        lam, nu = self.rates(home, away)
        tot = lam + nu
        return {"home": round(lam, 2), "away": round(nu, 2), "total": round(tot, 2),
                "over": {str(l): round(self.total_over(tot, l), 3) for l in lines},
                "point": count_summary(self.nb_pmf(tot))}


def poisson_matrix(lam, nu, max_goals=10):
    g = np.arange(max_goals + 1)
    px = np.exp(g * np.log(lam) - lam - gammaln(g + 1))
    py = np.exp(g * np.log(nu) - nu - gammaln(g + 1))
    m = np.outer(px, py)
    return m / m.sum()


def goal_summary(m):
    gi, gj = np.indices(m.shape)
    tot = gi + gj
    return {"btts": float(m[1:, 1:].sum()), **{f"over_{l}": float(m[tot > l].sum()) for l in (1.5, 2.5, 3.5)}}


def rates_from_outcome(p_home, p_away, total):
    """Poisson rates (lam, nu) with lam + nu = total whose win-minus-loss gap matches the given outcome probabilities
    (used for cup matches, where no goal model is fitted)."""
    target = p_home - p_away
    lo, hi = 0.05, total - 0.05
    for _ in range(40):
        lam = (lo + hi) / 2
        m = poisson_matrix(lam, total - lam)
        diff = np.tril(m, -1).sum() - np.triu(m, 1).sum()
        if diff < target:
            lo = lam
        else:
            hi = lam
    lam = (lo + hi) / 2
    return lam, total - lam


STATS_URL = "https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data-2000-2025/main/data/Matches.csv"


def map_team_names(raw_names, known, fd_aliases, clean):
    """football-data style names -> the spelling used in `known` (set of canonical names for that league)."""
    import difflib
    out = {}
    low = {k.lower(): k for k in known}
    for n in raw_names:
        n0 = str(n).strip()
        c = clean(fd_aliases.get(n0, n0))
        if c in known:
            out[n] = c
            continue
        if c.lower() in low:
            out[n] = low[c.lower()]
            continue
        hit = difflib.get_close_matches(c, list(known), n=1, cutoff=0.8)
        if not hit:
            hit = [k for k in known if len(c) >= 4 and (c.lower() in k.lower() or k.lower() in c.lower())][:1]
        out[n] = hit[0] if hit else c
    return out


def build_stats_table(raw, matches, fd_aliases, clean):
    """raw = xgabora Matches.csv frame -> tidy table date,home,away,hc,ac,hy,ay,league with our team names."""
    raw = raw[raw.Division.isin(DIV_TO_LEAGUE)].copy()
    raw["date"] = pd.to_datetime(raw["MatchDate"], errors="coerce")
    raw = raw.dropna(subset=["date"])
    raw = raw[raw.date >= pd.Timestamp("2018-07-01")]
    frames = []
    for div, g in raw.groupby("Division"):
        lg = DIV_TO_LEAGUE[div]
        mm = matches[matches.league == lg]
        known = set(mm.home) | set(mm.away)
        names = map_team_names(set(g.HomeTeam) | set(g.AwayTeam), known, fd_aliases, clean)
        t = pd.DataFrame({"date": g.date.values, "home": g.HomeTeam.map(names).values, "away": g.AwayTeam.map(names).values,
                          "hc": g.HomeCorners.values, "ac": g.AwayCorners.values,
                          "hy": g.HomeYellow.values, "ay": g.AwayYellow.values, "league": lg})
        frames.append(t)
    return pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)


# ============================================================ ESPN feed
ESPN_SLUGS = {
    "EPL": "eng.1", "Championship": "eng.2", "LaLiga": "esp.1", "LaLiga2": "esp.2", "Bundesliga": "ger.1",
    "Bundesliga2": "ger.2", "SerieA": "ita.1", "SerieB": "ita.2", "Ligue1": "fra.1", "Ligue2": "fra.2",
    "SuperLig": "tur.1", "PrimeiraLiga": "por.1", "Eredivisie": "ned.1", "SaudiPL": "ksa.1",
    "UCL": "uefa.champions", "UEL": "uefa.europa", "UECL": "uefa.europa.conf",
}
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
# Request shapes tried in order until one is accepted (ESPN answers 400 to shapes it does not like); the working one is remembered.
ESPN_SHAPES = [
    ("?dates={a}-{b}&limit=500", 30),
    ("?dates={a}-{b}", 30),
    ("?dates={a}-{b}", 7),
    ("?dates={a}", 1),
]
_ESPN_SHAPE = [0]
NOT_90MIN = ("PEN", "AET", "EXTRA", "SHOOTOUT")


def parse_espn_events(payload, league):
    """-> (results, fixtures): lists of tuples (date, home, away, hg, ag) / (date, home, away)."""
    res, fix = [], []
    for ev in payload.get("events", []) or []:
        try:
            comp = ev["competitions"][0]
            cs = {c["homeAway"]: c for c in comp["competitors"]}
            home, away = cs["home"]["team"]["displayName"], cs["away"]["team"]["displayName"]
            when = pd.Timestamp(ev["date"]).tz_convert("UTC").tz_localize(None).normalize()
            st = (ev.get("status") or comp.get("status") or {}).get("type", {})
            name = str(st.get("name", "")).upper()
            if st.get("completed") or st.get("state") == "post":
                if any(k in name for k in NOT_90MIN):
                    continue
                res.append((when, home, away, int(float(cs["home"]["score"])), int(float(cs["away"]["score"]))))
            elif st.get("state") == "pre":
                fix.append((when, home, away))
        except (KeyError, IndexError, ValueError, TypeError):
            continue
    return res, fix


def parse_espn_logos(payload):
    """-> list of (team name, logo url) from the competitors of every event."""
    out = []
    for ev in payload.get("events", []) or []:
        try:
            for c in ev["competitions"][0]["competitors"]:
                t = c["team"]
                url = t.get("logo") or ((t.get("logos") or [{}])[0].get("href"))
                if url and str(url).startswith("http"):
                    out.append((t["displayName"], str(url).replace("http://", "https://", 1)))
        except (KeyError, IndexError, TypeError, AttributeError):
            continue
    return out


def _dec(v):
    """American moneyline (-150, +250, 'EVEN') or decimal odds -> decimal odds, else None."""
    try:
        if isinstance(v, str):
            t = v.strip().upper()
            if t in ("EVEN", "EV", "PK"):
                return 2.0
            v = t.replace("+", "")
        v = float(v)
    except (TypeError, ValueError):
        return None
    if abs(v) >= 100:
        return 1 + v / 100 if v > 0 else 1 + 100 / abs(v)
    return v if 1.0 < v < 100 else None


def parse_espn_odds(payload, league):
    """-> list of (date, home, away, p_home, p_draw, p_away): bookmaker prices with the margin removed (upcoming only)."""
    out = []
    for ev in payload.get("events", []) or []:
        try:
            comp = ev["competitions"][0]
            cs = {c["homeAway"]: c for c in comp["competitors"]}
            st = (ev.get("status") or comp.get("status") or {}).get("type", {})
            od = (comp.get("odds") or [None])[0]
            if st.get("state") != "pre" or not od:
                continue
            h = a = d = None
            if od.get("homeTeamOdds"):
                h, a = od["homeTeamOdds"].get("moneyLine"), (od.get("awayTeamOdds") or {}).get("moneyLine")
                d = (od.get("drawOdds") or {}).get("moneyLine")
            ml = od.get("moneyline") or {}
            if h is None and ml:
                def side(k):
                    x = ml.get(k) or {}
                    for t in ("close", "current", "open"):
                        v = (x.get(t) or {}).get("odds")
                        if v is not None:
                            return v
                    return None
                h, d, a = side("home"), side("draw"), side("away")
            dec = [_dec(x) for x in (h, d, a)]
            if None in dec:
                continue
            inv = np.array([1 / x for x in dec])
            p = inv / inv.sum()
            when = pd.Timestamp(ev["date"]).tz_convert("UTC").tz_localize(None).normalize()
            out.append((when, cs["home"]["team"]["displayName"], cs["away"]["team"]["displayName"],
                        float(p[0]), float(p[1]), float(p[2])))
        except (KeyError, IndexError, ValueError, TypeError):
            continue
    return out


def _get_json(url, tries=2):
    import urllib.request
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
        except Exception as e:   # network / format problems must not crash the pipeline
            last = e
            time.sleep(1.0)
    raise last


def _window(slug, a, b):
    """All events between a and b (inclusive). Falls back through ESPN_SHAPES when the feed answers 400."""
    last = None
    for k in range(_ESPN_SHAPE[0], len(ESPN_SHAPES)):
        query, step = ESPN_SHAPES[k]
        try:
            events, cur = [], a
            while cur <= b:
                nxt = min(cur + pd.Timedelta(days=step - 1), b)
                url = ESPN_BASE.format(slug=slug) + query.format(a=cur.strftime("%Y%m%d"), b=nxt.strftime("%Y%m%d"))
                events += (_get_json(url, tries=1).get("events") or [])
                cur = nxt + pd.Timedelta(days=1)
            _ESPN_SHAPE[0] = k
            return events
        except Exception as e:
            last = e
            if "400" not in str(e) and "404" not in str(e):
                raise
    raise last


def fetch_competition(slug, league, start, end, step_days=60):
    res, fix, odds, logos = [], [], [], []
    cur, end = pd.Timestamp(start), pd.Timestamp(end)
    while cur <= end:
        nxt = min(cur + pd.Timedelta(days=step_days), end)
        payload = {"events": _window(slug, cur, nxt)}
        r, f = parse_espn_events(payload, league)
        res += r
        fix += f
        odds += parse_espn_odds(payload, league)
        logos += parse_espn_logos(payload)
        cur = nxt + pd.Timedelta(days=1)
    return res, fix, odds, logos


def canon_names(df, league, matches, known_all):
    """Map ESPN team names to the spelling used elsewhere (league names first, then every known club)."""
    if not len(df):
        return df
    if league == "SaudiPL":
        return df
    if league in CUPS:
        known = known_all
    else:
        g = matches[matches.league == league]
        known = set(g.home) | set(g.away)
    names = map_team_names(set(df.home) | set(df.away), known, FD_ALIASES, clean_name)
    df = df.copy()
    df["home"], df["away"] = df.home.map(names), df.away.map(names)
    return df


def cmd_espn_fetch(data_dir, matches, back_days=45, ahead_days=35, saudi_from="2023-08-01"):
    today = pd.Timestamp.today().normalize()
    known_all = set(matches.home) | set(matches.away)
    resf, fixf, oddf, logof, report = [], [], [], [], []
    old_path = os.path.join(data_dir, "espn_results.csv")
    old = pd.read_csv(old_path, parse_dates=["date"]) if os.path.exists(old_path) else pd.DataFrame()
    failed_in_a_row = 0
    for lg, slug in ESPN_SLUGS.items():
        if failed_in_a_row >= 2:          # the feed is unreachable from here: do not wait through every competition
            report.append((lg, "skipped", "feed unreachable (two failures in a row)"))
            continue
        have_hist = len(old) and (old.league == lg).sum() > 200
        start = today - pd.Timedelta(days=back_days)
        if lg == "SaudiPL" and not have_hist:
            start = pd.Timestamp(saudi_from)          # one-off history to rate the teams
        try:
            r, f, o, lo = fetch_competition(slug, lg, start, today + pd.Timedelta(days=ahead_days))
        except Exception as e:
            report.append((lg, "FAILED", f"{type(e).__name__}: {e}"))
            failed_in_a_row += 1
            continue
        failed_in_a_row = 0
        rd = canon_names(pd.DataFrame(r, columns=["date", "home", "away", "hg", "ag"]), lg, matches, known_all)
        fd = canon_names(pd.DataFrame(f, columns=["date", "home", "away"]), lg, matches, known_all)
        rd["league"], fd["league"] = lg, lg
        od = canon_names(pd.DataFrame(o, columns=["date", "home", "away", "ph", "pd", "pa"]), lg, matches, known_all)
        od["league"] = lg
        lg_df = canon_names(pd.DataFrame({"home": [x[0] for x in lo], "away": [x[0] for x in lo], "url": [x[1] for x in lo]}),
                            lg, matches, known_all)
        logof.append(pd.DataFrame({"team": lg_df.home, "url": lg_df.url}))
        resf.append(rd)
        fixf.append(fd)
        oddf.append(od)
        report.append((lg, "ok", f"{len(rd)} results, {len(fd)} fixtures, {len(od)} with market prices"))
    if not resf:
        return report
    new = pd.concat(resf, ignore_index=True)
    if len(old):
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(["league", "home", "away", "date"], keep="last").sort_values("date")
    new.to_csv(old_path, index=False)
    pd.concat(fixf, ignore_index=True).drop_duplicates(["league", "home", "away", "date"]).to_csv(
        os.path.join(data_dir, "espn_fixtures.csv"), index=False)
    pd.concat(oddf, ignore_index=True).drop_duplicates(["league", "home", "away", "date"]).to_csv(
        os.path.join(data_dir, "espn_odds.csv"), index=False)
    if logof:
        lp = os.path.join(data_dir, "espn_logos.csv")
        lg_all = pd.concat(([pd.read_csv(lp)] if os.path.exists(lp) else []) + logof, ignore_index=True)
        lg_all.dropna().drop_duplicates("team", keep="last").to_csv(lp, index=False)
    return report


# ============================================================ injuries (FPL)
FPL_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"


def fetch_injuries(data_dir, matches):
    data = _get_json(FPL_URL, tries=2)
    teams = {t["id"]: t["name"] for t in data["teams"]}
    known = set(matches[matches.league == "EPL"].home) | set(matches[matches.league == "EPL"].away)
    names = map_team_names(set(teams.values()), known, {**FD_ALIASES, "Man Utd": "Manchester United",
                                                       "Nott'm Forest": "Nottingham Forest"}, clean_name)
    top = {}
    for e in data["elements"]:
        top[e["team"]] = max(top.get(e["team"], 0), e.get("minutes") or 0)
    rows = []
    for e in data["elements"]:
        status, chance = e.get("status"), e.get("chance_of_playing_next_round")
        if status not in ("i", "s", "d"):          # a = available; n/u = not with the club
            continue
        if status == "d" and (chance is None or chance >= 75):
            continue
        out_prob = 1.0 if status in ("i", "s") and (chance is None or chance == 0) else 1.0 - (chance or 0) / 100.0
        share = (e.get("minutes") or 0) / max(1, top.get(e["team"], 1))
        w = 1.0 if share >= 0.5 else 0.5 if share >= 0.25 else 0.0
        if w == 0 or out_prob <= 0:
            continue
        rows.append({"team": names.get(teams[e["team"]], teams[e["team"]]), "player": e["web_name"],
                     "weight": round(w * out_prob, 2), "status": status, "news": (e.get("news") or "")[:80]})
    df = pd.DataFrame(rows, columns=["team", "player", "weight", "status", "news"])
    df.to_csv(os.path.join(data_dir, "injuries_epl.csv"), index=False)
    return df


def load_injuries(data_dir, max_age_days=3):
    """-> ({team: summed weight}, {team: ['Saka', ...] regulars first}); empty if the file is missing or stale."""
    p = os.path.join(data_dir, "injuries_epl.csv")
    if not os.path.exists(p) or time.time() - os.path.getmtime(p) > max_age_days * 86400:
        return {}, {}
    d = pd.read_csv(p)
    w, who = {}, {}
    for r in d.sort_values("weight", ascending=False).itertuples():
        w[r.team] = w.get(r.team, 0.0) + float(r.weight)
        if r.weight >= 0.5:
            who.setdefault(r.team, []).append(str(r.player))
    return w, who


# ============================================================ prediction log
LOG_COLS = ["key", "date", "league", "home", "away", "p_home", "p_draw", "p_away", "pick", "conf",
            "m_home", "m_draw", "m_away", "logged", "result", "g_mode", "g_lo", "g_hi", "g_actual"]


def log_path(data_dir):
    return os.path.join(data_dir, "predictions_log.csv")


def load_log(path):
    if os.path.exists(path):
        try:
            d = pd.read_csv(path)
            for c in LOG_COLS:
                if c not in d.columns:
                    d[c] = np.nan
            return d[LOG_COLS]
        except Exception:
            pass
    return pd.DataFrame(columns=LOG_COLS)


def update_log(path, rows, matches, today):
    """Add today's/upcoming predictions that are not logged yet, then score every logged match that now has a result."""
    log = load_log(path)
    seen = {}
    for r in log.itertuples():
        seen.setdefault((r.league, r.home, r.away), []).append(pd.Timestamp(r.date))
    new = []
    for r in rows:
        d = pd.Timestamp(r["date"])
        if d < today:
            continue
        if any(abs((d - x).days) <= 3 for x in seen.get((r["league"], r["home"], r["away"]), [])):
            continue
        mk = r.get("mk") or [np.nan] * 3
        new.append({"key": f'{r["league"]}|{r["home"]}|{r["away"]}|{r["date"]}', "date": r["date"], "league": r["league"],
                    "home": r["home"], "away": r["away"], "p_home": r["p"][0], "p_draw": r["p"][1], "p_away": r["p"][2],
                    "pick": r["pick"], "conf": r["conf"], "m_home": mk[0], "m_draw": mk[1], "m_away": mk[2],
                    "logged": str(today.date()), "result": np.nan,
                    "g_mode": r["goals"]["point"]["mode"], "g_lo": r["goals"]["point"]["lo"], "g_hi": r["goals"]["point"]["hi"], "g_actual": np.nan})
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True)
    if len(log):
        res = {}
        lo = pd.to_datetime(log["date"]).min() - pd.Timedelta(days=4)
        for r in matches[matches.date >= lo].itertuples():
            res.setdefault((r.league, r.home, r.away), []).append((r.date, 0 if r.hg > r.ag else 1 if r.hg == r.ag else 2, int(r.hg + r.ag)))
        for i in log.index[log["result"].isna()]:
            r = log.loc[i]
            d = pd.Timestamp(r["date"])
            for md, out, tot in res.get((r["league"], r["home"], r["away"]), []):
                if -1 <= (md - d).days <= 3:
                    log.at[i, "result"] = out
                    log.at[i, "g_actual"] = tot
                    break
    log.to_csv(path, index=False)
    return log


def log_stats(log, group_of, thr):
    """Live record from the log: overall, confident picks, per group, vs the market, and the latest scored matches."""
    sc = log[log["result"].notna()].copy()
    out = {"logged": int(len(log)), "scored": int(len(sc)), "pending": int(len(log) - len(sc)),
           "since": str(log["date"].min()) if len(log) else None}
    if not len(sc):
        return out
    sc["ok"] = (sc["pick"] == sc["result"]).astype(float)
    sc["grp"] = sc["league"].map(group_of).fillna("other")
    out["hit"] = round(float(sc["ok"].mean()), 4)
    hi = sc[sc["conf"] >= thr]
    out["hi"] = {"n": int(len(hi)), "hit": round(float(hi["ok"].mean()), 4) if len(hi) else None}
    out["groups"] = {g: {"n": int(len(d)), "hit": round(float(d["ok"].mean()), 4),
                         "n_hi": int((d["conf"] >= thr).sum()),
                         "hit_hi": round(float(d[d["conf"] >= thr]["ok"].mean()), 4) if (d["conf"] >= thr).any() else None}
                     for g, d in sc.groupby("grp")}
    mk = sc.dropna(subset=["m_home"])
    if len(mk):
        pm = mk[["m_home", "m_draw", "m_away"]].values.astype(float)
        pp = mk[["p_home", "p_draw", "p_away"]].values.astype(float)
        y = mk["result"].astype(int).values
        idx = np.arange(len(y))
        out["market"] = {"n": int(len(mk)),
                         "model_hit": round(float((pp.argmax(1) == y).mean()), 4),
                         "market_hit": round(float((pm.argmax(1) == y).mean()), 4),
                         "model_ll": round(float(-np.log(np.maximum(pp[idx, y], 1e-9)).mean()), 4),
                         "market_ll": round(float(-np.log(np.maximum(pm[idx, y], 1e-9)).mean()), 4)}
    gg = sc.dropna(subset=["g_mode", "g_actual"])
    if len(gg):
        out["goals"] = {"n": int(len(gg)), "exact": round(float((gg["g_mode"] == gg["g_actual"]).mean()), 4),
                        "in_range": round(float(((gg["g_actual"] >= gg["g_lo"]) & (gg["g_actual"] <= gg["g_hi"])).mean()), 4),
                        "mae": round(float((gg["g_mode"] - gg["g_actual"]).abs().mean()), 3)}
    rec = sc.sort_values("date", ascending=False).head(12)
    out["recent"] = [{"date": str(r.date), "league": r.league, "home": r.home, "away": r.away, "pick": int(r.pick),
                      "result": int(r.result), "conf": round(float(r.conf), 3)} for r in rec.itertuples()]
    return out


# ============================================================ xG + lineup enrichment
FPL_REPO = "https://github.com/vaastav/Fantasy-Premier-League.git"
FPL_ALIASES = {
    "Man City": "Manchester City", "Man Utd": "Manchester United", "Spurs": "Tottenham Hotspur",
    "Tottenham": "Tottenham Hotspur", "Wolves": "Wolverhampton Wanderers", "Newcastle": "Newcastle United",
    "Brighton": "Brighton & Hove Albion", "Leicester": "Leicester City", "Leeds": "Leeds United",
    "West Ham": "West Ham United", "Nott'm Forest": "Nottingham Forest", "Sheffield Utd": "Sheffield United",
    "West Brom": "West Bromwich Albion", "Norwich": "Norwich City", "Ipswich": "Ipswich Town", "Luton": "Luton Town",
}
LOOKBACK, MIN_PRIOR, REGULAR_SHARE, STARTED_MIN = 8, 3, 0.5, 45


def _key(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


def _canon(name, known):
    n = name.replace("_", " ").strip()
    n = clean_name(FPL_ALIASES.get(n, n))
    if n in known:
        return n
    keys = {_key(k): k for k in known}
    if _key(n) in keys:
        return keys[_key(n)]
    hit = [k for kk, k in keys.items() if _key(n) in kk or kk in _key(n)]
    if len(hit) == 1:
        return hit[0]
    close = difflib.get_close_matches(n, list(known), n=1, cutoff=0.75)
    return close[0] if close else None


def _sy(dates):
    return np.where(dates.dt.month >= 7, dates.dt.year, dates.dt.year - 1)


def fetch_fpl(data_dir):
    target = os.path.join(data_dir, "fpl")
    if os.path.isdir(os.path.join(target, ".git")):
        subprocess.run(["git", "-C", target, "pull", "-q"], check=False)
    else:
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", FPL_REPO, target], check=True)
    subprocess.run(["git", "-C", target, "sparse-checkout", "set", "--no-cone",
                    "/data/*/understat/understat_*.csv", "/data/*/gws/merged_gw.csv"], check=True)
    return target


def _understat_xg(fpl, epl, known, unmatched):
    parts = []
    for f in glob.glob(os.path.join(fpl, "*", "understat", "understat_*.csv")):
        base = os.path.basename(f)[len("understat_"):-4]
        if base in ("player", "team"):
            continue
        team = _canon(base, known)
        if team is None:
            unmatched.add(base)
            continue
        d = pd.read_csv(f)
        d = d[d["h_a"] == "h"]
        parts.append(pd.DataFrame({"home": team, "udate": pd.to_datetime(d["date"]).dt.normalize(),
                                   "hg": d["scored"].astype(int), "ag": d["missed"].astype(int),
                                   "xgh": d["xG"].astype(float), "xga": d["xGA"].astype(float)}))
    if not parts:
        return pd.DataFrame(columns=["mid", "xgh", "xga"])
    u = pd.concat(parts, ignore_index=True)
    u["sy"] = _sy(u["udate"])
    u["uid"] = np.arange(len(u))
    c = u.merge(epl[["mid", "home", "hg", "ag", "sy", "date"]], on=["home", "hg", "ag", "sy"])
    c["dd"] = (c["udate"] - c["date"]).abs().dt.days
    c = c[c["dd"] <= 1].sort_values("dd").drop_duplicates("uid").drop_duplicates("mid")
    return c[["mid", "xgh", "xga"]]


def _season_file(path, epl, known, unmatched):
    """Per-fixture xG sums and missing-regular counts from one FPL merged_gw.csv."""
    season = path.split(os.sep)[-3]
    sy = int(season[:4])
    try:
        d = pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        d = pd.read_csv(path, low_memory=False, encoding="latin-1")
    if "team" not in d.columns or "fixture" not in d.columns:
        return None, None
    pid = "element" if "element" in d.columns else "name"
    d = d.dropna(subset=["fixture", "kickoff_time", "team"]).copy()
    d["fixture"] = d["fixture"].astype(int)
    d["minutes"] = pd.to_numeric(d["minutes"], errors="coerce").fillna(0)
    d["home_flag"] = d["was_home"].astype(str).str.lower().eq("true")
    d["kick"] = pd.to_datetime(d["kickoff_time"], utc=True, errors="coerce")
    tmap = {t: _canon(t, known) for t in d["team"].unique()}
    unmatched.update(t for t, v in tmap.items() if v is None)
    d["tname"] = d["team"].map(tmap)
    d = d.dropna(subset=["tname"])
    fx = d.groupby("fixture").agg(kick=("kick", "min"))
    fx["home"] = d[d.home_flag].groupby("fixture")["tname"].first()
    fx["away"] = d[~d.home_flag].groupby("fixture")["tname"].first()
    fx = fx.dropna(subset=["home", "away"]).reset_index()
    # --- missing regulars per (fixture, team)
    miss = {}
    for team, g in d.groupby("tname"):
        fids = fx[(fx.home == team) | (fx.away == team)].sort_values("kick")["fixture"].tolist()
        piv = g.pivot_table(index=pid, columns="fixture", values="minutes", aggfunc="sum").reindex(columns=fids)
        M = piv.values
        started = np.where(np.isnan(M), np.nan, (M >= STARTED_MIN).astype(float))
        for j, fid in enumerate(fids):
            lo = max(0, j - LOOKBACK)
            if j - lo < MIN_PRIOR:
                miss[(fid, team)] = 0.0
                continue
            blk = started[:, lo:j]
            cnt = (~np.isnan(blk)).sum(axis=1)
            share = np.where(cnt >= MIN_PRIOR, np.nansum(blk, axis=1) / np.maximum(cnt, 1), 0.0)
            absent = (M[:, j] == 0)                       # has a row for this match but played 0 minutes
            sel = absent & (share >= REGULAR_SHARE)
            miss[(fid, team)] = float(share[sel].sum())
    fx["abs_h"] = [miss.get((f, h), np.nan) for f, h in zip(fx.fixture, fx.home)]
    fx["abs_a"] = [miss.get((f, a), np.nan) for f, a in zip(fx.fixture, fx.away)]
    # --- xG as sum of players' expected_goals
    if "expected_goals" in d.columns:
        x = d.groupby(["fixture", "home_flag"])["expected_goals"].apply(lambda s: pd.to_numeric(s, errors="coerce").sum()).unstack()
        fx["xgh"] = fx["fixture"].map(x.get(True)) if True in x.columns else np.nan
        fx["xga"] = fx["fixture"].map(x.get(False)) if False in x.columns else np.nan
    else:
        fx["xgh"] = fx["xga"] = np.nan
    fx["sy"] = sy
    m = fx.merge(epl[["mid", "home", "away", "sy"]], on=["home", "away", "sy"])
    return m[["mid", "abs_h", "abs_a", "xgh", "xga"]], season


def build_enrichment(data_dir, matches):
    """Write <data>/xg.csv and <data>/lineups.csv for the Premier League; return a coverage report."""
    fpl = os.path.join(data_dir, "fpl", "data")
    epl = matches[matches.league == "EPL"].copy()
    epl["sy"] = _sy(epl["date"])
    epl["mid"] = epl.index
    known = set(epl.home) | set(epl.away)
    unmatched = set()
    ux = _understat_xg(fpl, epl, known, unmatched)
    fx_parts = []
    for p in sorted(glob.glob(os.path.join(fpl, "*", "gws", "merged_gw.csv"))):
        res, season = _season_file(p, epl, known, unmatched)
        if res is not None:
            fx_parts.append(res)
    fx = pd.concat(fx_parts, ignore_index=True) if fx_parts else pd.DataFrame(columns=["mid", "abs_h", "abs_a", "xgh", "xga"])
    fx = fx.drop_duplicates("mid")
    # xG: Understat where available, otherwise FPL sums
    fx_x = fx.dropna(subset=["xgh", "xga"])[["mid", "xgh", "xga"]]
    fx_x = fx_x[~fx_x.mid.isin(ux.mid)]
    xg = pd.concat([ux.assign(source="understat"), fx_x.assign(source="fpl")], ignore_index=True)
    xg = xg.merge(epl[["mid", "date", "home", "away"]], on="mid")
    xg = xg.rename(columns={"xgh": "xg_home", "xga": "xg_away"})[["date", "home", "away", "xg_home", "xg_away", "source"]]
    lu = fx.dropna(subset=["abs_h", "abs_a"]).merge(epl[["mid", "date", "home", "away"]], on="mid")
    lu = lu.rename(columns={"abs_h": "abs_home", "abs_a": "abs_away"})[["date", "home", "away", "abs_home", "abs_away"]]
    xg.sort_values("date").to_csv(os.path.join(data_dir, "xg.csv"), index=False)
    lu.sort_values("date").to_csv(os.path.join(data_dir, "lineups.csv"), index=False)
    return {"epl_matches": len(epl), "xg_rows": len(xg), "xg_understat": int((xg.source == "understat").sum()),
            "xg_fpl": int((xg.source == "fpl").sum()), "lineup_rows": len(lu), "unmatched_teams": sorted(unmatched),
            "xg_range": (str(xg.date.min().date()), str(xg.date.max().date())) if len(xg) else None,
            "lineup_range": (str(lu.date.min().date()), str(lu.date.max().date())) if len(lu) else None}


def attach_enrichment(matches, data_dir):
    """Left-merge xg.csv / lineups.csv (if present) onto matches as columns xgh, xga, abs_h, abs_a."""
    for col in ("xgh", "xga", "abs_h", "abs_a"):
        if col not in matches.columns:
            matches[col] = np.nan
    key = ["date", "home", "away"]
    for fname, cols in (("xg.csv", {"xg_home": "xgh", "xg_away": "xga"}), ("lineups.csv", {"abs_home": "abs_h", "abs_away": "abs_a"})):
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            continue
        e = pd.read_csv(path, parse_dates=["date"])
        e["date"] = e["date"].dt.normalize()
        for c in ("home", "away"):
            e[c] = e[c].map(clean_name)
        e = e.rename(columns=cols).drop_duplicates(key)[key + list(cols.values())]
        matches = matches.drop(columns=list(cols.values())).merge(e, on=key, how="left")
    return matches.sort_values("date").reset_index(drop=True)


# ============================================================ results-only model
def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def xg_result_probs(xh, xa, max_goals=12):
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g[None, :], np.asarray(xh)[:, None])
    pa = poisson.pmf(g[None, :], np.asarray(xa)[:, None])
    joint = ph[:, :, None] * pa[:, None, :]
    gi, gj = np.indices((max_goals + 1, max_goals + 1))
    q = np.stack([joint[:, gi > gj].sum(1), joint[:, gi == gj].sum(1), joint[:, gi < gj].sum(1)], axis=1)
    return q / q.sum(1, keepdims=True)


class OrderedLogit:
    def __init__(self, halflife_days=365.0, reg=1.0, max_years=6.0, alpha=0.0, lineups=False, reg_kappa=1.0,
                 group_col=None, reg_group=0.05):
        self.halflife = halflife_days
        self.reg = reg
        self.max_years = max_years
        self.alpha = alpha
        self.lineups = lineups
        self.reg_kappa = reg_kappa
        self.group_col = group_col       # e.g. 'home_grp': adds one strength offset per league (for cross-league cup models)
        self.reg_group = reg_group
        self.teams, self.idx = [], {}
        self.kappa = 0.0

    def fit(self, df, ref_date):
        ref_date = np.datetime64(ref_date)
        d = df[(df.date < ref_date) & (df.date >= ref_date - np.timedelta64(int(self.max_years * 365), "D"))]
        age = (ref_date - d.date.values.astype("datetime64[D]")).astype(float)
        w = np.exp(-np.log(2) * age / self.halflife) if np.isfinite(self.halflife) else np.ones_like(age)
        self.teams = sorted(set(d.home) | set(d.away))
        self.idx = {t: i for i, t in enumerate(self.teams)}
        n, m = len(self.teams), len(d)
        self.groups = ["_"]
        tg = np.zeros(n, dtype=int)
        if self.group_col:
            gmap = {}
            for t, g in zip(d.home, d[self.group_col]):
                gmap[t] = g
            for t, g in zip(d.away, d["away_grp"]):
                gmap.setdefault(t, g)
            self.groups = sorted(set(gmap.values()))
            gi = {g: i for i, g in enumerate(self.groups)}
            tg = np.array([gi[gmap[t]] for t in self.teams])
        self.tg = tg
        G = len(self.groups)
        hi = d.home.map(self.idx).values
        ai = d.away.map(self.idx).values
        y = np.where(d.hg.values > d.ag.values, 2, np.where(d.hg.values == d.ag.values, 1, 0))
        # class order inside the likelihood: 0 = away win, 1 = draw, 2 = home win
        W = np.zeros((m, 3))
        W[np.arange(m), y] = 1.0
        if self.alpha > 0 and "xgh" in d.columns:
            xh, xa = d["xgh"].values.astype(float), d["xga"].values.astype(float)
            have = np.isfinite(xh) & np.isfinite(xa)
            if have.any():
                q = xg_result_probs(xh[have], xa[have])[:, ::-1]        # -> (away, draw, home)
                W[have] = (1 - self.alpha) * W[have] + self.alpha * q
        dab = np.zeros(m)
        if self.lineups and "abs_h" in d.columns:
            dab = np.nan_to_num(d["abs_h"].values.astype(float) - d["abs_a"].values.astype(float))
        self.n_matches, self.n_xg = m, int(np.isfinite(d["xgh"].values.astype(float)).sum()) if "xgh" in d.columns else 0
        reg, rk = self.reg, self.reg_kappa

        def nll(p):
            h, dd, kap, r0 = p[0], p[1], p[2], p[3:3 + n]
            off = p[3 + n:]
            r = r0 + off[tg]
            s = h + r[hi] - r[ai] - kap * dab
            a, b = _sig(-dd - s), _sig(dd - s)
            pr = np.maximum(np.stack([a, b - a, 1 - b], axis=1), 1e-12)
            ap, bp = a * (1 - a), b * (1 - b)
            gs = np.stack([-ap, ap - bp, bp], axis=1) / pr
            gd = np.stack([-ap, ap + bp, -bp], axis=1) / pr
            f = (-(w[:, None] * W * np.log(pr)).sum() + reg * (r0 @ r0) + 50.0 * r0.sum() ** 2 + rk * kap ** 2
                 + self.reg_group * (off @ off))
            GS, GD = w * (W * gs).sum(1), w * (W * gd).sum(1)
            g = np.zeros_like(p)
            g[0] = -GS.sum()
            g[1] = -GD.sum()
            g[2] = (GS * dab).sum() + 2 * rk * kap
            gr = -(np.bincount(hi, GS, n) - np.bincount(ai, GS, n))
            g[3:3 + n] = gr + 2 * reg * r0 + 100.0 * r0.sum()
            g[3 + n:] = np.bincount(tg, gr, G) + 2 * self.reg_group * off
            return f, g

        p0 = np.zeros(3 + n + G)
        p0[0], p0[1] = 0.3, 0.7
        bounds = [(-1, 2), (0.05, 3), (0.0, 1.0 if self.lineups else 0.0)] + [(-4, 4)] * n + ([(-2, 2)] * G if self.group_col else [(0, 0)] * G)
        res = minimize(nll, p0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
        self.home, self.d, self.kappa = res.x[0], res.x[1], res.x[2]
        self.off = res.x[3 + n:]
        self.r = res.x[3:3 + n] + self.off[tg]          # effective rating (team + league offset)
        self.group_of = {t: self.groups[tg[i]] for i, t in enumerate(self.teams)}
        self.team_weight = np.bincount(hi, w, n) + np.bincount(ai, w, n)
        return self

    def known(self, team):
        return team in self.idx

    def probs(self, home, away, abs_h=0.0, abs_a=0.0):
        rh = self.r[self.idx[home]] if home in self.idx else 0.0
        ra = self.r[self.idx[away]] if away in self.idx else 0.0
        s = self.home + rh - ra - self.kappa * (abs_h - abs_a)
        a, b = _sig(-self.d - s), _sig(self.d - s)
        return 1 - b, b - a, a          # home, draw, away


# ============================================================ prediction engine
CUPS = ("UCL", "UEL", "UECL")
# code: (English name, Arabic name, group used for the backtest statistics)
COMPS = {
    "EPL": ("Premier League", "الدوري الإنجليزي الممتاز", "top5"),
    "LaLiga": ("La Liga", "الدوري الإسباني", "top5"),
    "SerieA": ("Serie A", "الدوري الإيطالي", "top5"),
    "Bundesliga": ("Bundesliga", "الدوري الألماني", "top5"),
    "Ligue1": ("Ligue 1", "الدوري الفرنسي", "top5"),
    "Championship": ("Championship", "الدرجة الثانية الإنجليزية", "tier2"),
    "LaLiga2": ("La Liga 2", "الدرجة الثانية الإسبانية", "tier2"),
    "SerieB": ("Serie B", "الدرجة الثانية الإيطالية", "tier2"),
    "Bundesliga2": ("2. Bundesliga", "الدرجة الثانية الألمانية", "tier2"),
    "Ligue2": ("Ligue 2", "الدرجة الثانية الفرنسية", "tier2"),
    "SuperLig": ("Süper Lig", "الدوري التركي", "other"),
    "PrimeiraLiga": ("Primeira Liga", "الدوري البرتغالي", "other"),
    "Eredivisie": ("Eredivisie", "الدوري الهولندي", "other"),
    "SaudiPL": ("Saudi Pro League", "الدوري السعودي", "saudi"),
    "UCL": ("Champions League", "دوري أبطال أوروبا", "cups"),
    "UEL": ("Europa League", "الدوري الأوروبي", "cups"),
    "UECL": ("Conference League", "دوري المؤتمر", "cups"),
}
LEAGUE_NAMES = {k: v[0] for k, v in COMPS.items()}
GROUP_OF = {k: v[2] for k, v in COMPS.items()}
CORNER_LINES = (8.5, 9.5, 10.5, 11.5)
YELLOW_LINES = (2.5, 3.5, 4.5, 5.5)
DEFAULT_HALFLIFE, DEFAULT_REG = 365.0, 0.5   # chosen by walk-forward tuning on 2023-24 and 2024-25
DEFAULT_ALPHA, DEFAULT_LINEUPS = 0.25, True  # xG weight / lineup feature, chosen on 2023-25 Premier League walk-forward


def add_groups(matches):
    """Add home_grp / away_grp = each team's domestic league ('OTHER' for clubs outside our leagues)."""
    dom = matches[~matches.league.isin(CUPS)].sort_values("date")
    tl = {}
    for r in dom.itertuples():
        tl[r.home] = r.league
        tl[r.away] = r.league
    out = matches.copy()
    out["home_grp"] = out.home.map(tl).fillna("OTHER")
    out["away_grp"] = out.away.map(tl).fillna("OTHER")
    return out


def pooled_model(matches, ref):
    """One rating scale for every club (domestic + cup matches) with a strength offset per league."""
    return OrderedLogit(DEFAULT_HALFLIFE, DEFAULT_REG, group_col="home_grp").fit(add_groups(matches), ref)


class Engine:
    def __init__(self, matches, stats=None, ref=None):
        self.m = matches
        self.stats = stats
        self.ref = np.datetime64(ref if ref is not None else (matches.date.max() + pd.Timedelta(days=1)).date())
        self.ol, self.dc, self.cm = {}, {}, {}
        self._pool = None
        self.cup_total = {}
        for c in CUPS:
            allc = matches[matches.league == c]
            d = allc[allc.date >= allc.date.max() - pd.Timedelta(days=1100)] if len(allc) else allc
            # half recent seasons, half the whole history (keeps one unusual season from dominating)
            self.cup_total[c] = float(0.5 * (d.hg + d.ag).mean() + 0.5 * (allc.hg + allc.ag).mean()) if len(d) > 50 else 2.8

    def last_date(self, lg):
        g = self.m[self.m.league == lg]
        return g.date.max() if len(g) else None

    def _ol(self, lg):
        if lg not in self.ol:
            g = self.m[self.m.league == lg]
            self.ol[lg] = OrderedLogit(DEFAULT_HALFLIFE, DEFAULT_REG, alpha=DEFAULT_ALPHA, lineups=DEFAULT_LINEUPS).fit(g, self.ref)
        return self.ol[lg]

    def _dc(self, lg):
        if lg not in self.dc:
            self.dc[lg] = DixonColes(DEFAULT_HALFLIFE, DEFAULT_REG).fit(self.m[self.m.league == lg], self.ref)
        return self.dc[lg]

    def _pool_model(self):
        if self._pool is None:
            self._pool = pooled_model(self.m, self.ref)
        return self._pool

    def _count(self, lg, stat):
        key = (lg, stat)
        if key not in self.cm:
            cm = None
            if self.stats is not None and len(self.stats):
                g = self.stats[self.stats.league == lg]
                cols = ("hc", "ac") if stat == "corners" else ("hy", "ay")
                if len(g) > 200:
                    cm = CountModel().fit(g, cols[0], cols[1], self.ref)
                    if not cm.fitted:
                        cm = None
            self.cm[key] = cm
        return self.cm[key]

    def known(self, lg, home, away):
        mod = self._pool_model() if lg in CUPS else self._ol(lg)
        return mod.known(home) and mod.known(away)

    def predict(self, lg, home, away, abs_h=0.0, abs_a=0.0):
        cup = lg in CUPS
        if cup:
            mod = self._pool_model()
            p = np.array(mod.probs(home, away))
            lam, nu = rates_from_outcome(p[0], p[2], self.cup_total[lg])
            gs = goal_summary(poisson_matrix(lam, nu))
            goals = {"h": lam, "a": nu}
        else:
            mod = self._ol(lg)
            p = np.array(mod.probs(home, away, abs_h, abs_a))
            s = self._dc(lg).summary(home, away)
            gs = {"btts": s["btts"], "over_1.5": s["over_1.5"], "over_2.5": s["over_2.5"], "over_3.5": s["over_3.5"]}
            goals = {"h": s["xg_home"], "a": s["xg_away"]}
        goals.update({"total": goals["h"] + goals["a"], **gs})
        goals["point"] = count_summary(poisson_pmf(goals["total"]))
        sm = poisson_matrix(goals["h"], goals["a"])
        i, j = np.unravel_index(sm.argmax(), sm.shape)
        goals["score"] = [int(i), int(j), round(float(sm.max()), 3)]
        out = {"p": p, "pick": int(p.argmax()), "conf": float(p.max()), "goals": goals, "corners": None, "yellow": None}
        if not cup:
            for stat, lines in (("corners", CORNER_LINES), ("yellow", YELLOW_LINES)):
                cm = self._count(lg, stat)
                if cm is not None and cm.known(home) and cm.known(away):
                    out[stat] = cm.predict(home, away, lines)
        return out


# ============================================================ backtest
TUNE_SEASONS = ["2023-24", "2024-25"]
HOLDOUT_SEASONS = ["2025-26", "2026-27"]


def outcome_vec(hg, ag):
    return np.array([hg > ag, hg == ag, hg < ag], dtype=float)


def walk_forward(matches, league, seasons, halflife, reg, step_days=14, base_years=3, model_cls=DixonColes,
                 model_kwargs=None):
    model_kwargs = model_kwargs or {}
    g = matches[matches.league == league].reset_index(drop=True)
    test = g[g.season.isin(seasons)]
    if test.empty:
        return pd.DataFrame()
    start = test.date.min()
    rows = []
    cut = start
    end = test.date.max() + pd.Timedelta(days=1)
    while cut < end:
        nxt = cut + pd.Timedelta(days=step_days)
        chunk = test[(test.date >= cut) & (test.date < nxt)]
        if len(chunk) and ((g.date < cut) & (g.date >= cut - pd.Timedelta(days=365 * base_years))).sum() >= 150:
            dc = model_cls(halflife_days=halflife, reg=reg, **model_kwargs).fit(g, np.datetime64(cut.date()))
            past = g[(g.date < cut) & (g.date >= cut - pd.Timedelta(days=365 * base_years))]
            base = np.array([(past.hg > past.ag).mean(), (past.hg == past.ag).mean(), (past.hg < past.ag).mean()])
            for r in chunk.itertuples():
                if not (dc.known(r.home) and dc.known(r.away)):
                    continue
                if getattr(dc, "lineups", False):          # lineup is known ~1h before kickoff -> legit at prediction time
                    ph, pd_, pa = dc.probs(r.home, r.away, np.nan_to_num(getattr(r, "abs_h", 0.0)),
                                           np.nan_to_num(getattr(r, "abs_a", 0.0)))
                else:
                    ph, pd_, pa = dc.probs(r.home, r.away)
                rows.append((r.date, league, r.home, r.away, r.hg, r.ag, ph, pd_, pa, *base))
        cut = nxt
    cols = ["date", "league", "home", "away", "hg", "ag", "ph", "pd", "pa", "bh", "bd", "ba"]
    return pd.DataFrame(rows, columns=cols)


def walk_forward_cups(matches, seasons, step_months=3):
    """Cup matches predicted by ONE pooled model (all clubs on a common scale), refit every few months, no look-ahead."""
    m = add_groups(matches)
    cup = m[m.league.isin(CUPS) & m.season.isin(seasons)]
    if cup.empty:
        return pd.DataFrame()
    cuts = list(pd.date_range(cup.date.min().normalize().replace(day=1), cup.date.max() + pd.Timedelta(days=1),
                              freq=f"{step_months}MS"))
    cuts.append(cup.date.max() + pd.Timedelta(days=1))
    rows = []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        chunk = cup[(cup.date >= lo) & (cup.date < hi)]
        if chunk.empty:
            continue
        mod = OrderedLogit(DEFAULT_HALFLIFE, DEFAULT_REG, group_col="home_grp").fit(m, np.datetime64(lo.date()))
        past = cup[(cup.date < lo) & (cup.date >= lo - pd.Timedelta(days=1100))]
        base = ((past.hg > past.ag).mean(), (past.hg == past.ag).mean(), (past.hg < past.ag).mean()) if len(past) > 30 else (0.45, 0.25, 0.30)
        for r in chunk.itertuples():
            if mod.known(r.home) and mod.known(r.away):
                ph, pd_, pa = mod.probs(r.home, r.away)
                rows.append((r.date, r.league, r.home, r.away, r.hg, r.ag, ph, pd_, pa, *base))
    cols = ["date", "league", "home", "away", "hg", "ag", "ph", "pd", "pa", "bh", "bd", "ba"]
    return pd.DataFrame(rows, columns=cols)


def run_all(matches, kw):
    """Walk-forward predictions for every competition.  Top-5 leagues use the seasons the settings were tuned on as
    hold-out; every other competition had no tuning, so several seasons are fair game."""
    frames = []
    later = ["2023-24", "2024-25", "2025-26", "2026-27"]
    for lg, (en, ar, grp) in COMPS.items():
        if lg in CUPS or not (matches.league == lg).any():
            continue
        seasons = HOLDOUT_SEASONS if grp == "top5" else later
        f = walk_forward(matches, lg, seasons, DEFAULT_HALFLIFE, DEFAULT_REG, model_cls=OrderedLogit, model_kwargs=kw)
        if len(f):
            f["grp"] = grp
            frames.append(f)
            print(f"  {en:22s} {len(f):5d} matches", flush=True)
    c = walk_forward_cups(matches, later[:3])
    if len(c):
        c["grp"] = "cups"
        frames.append(c)
        print(f"  {'UEFA cups':22s} {len(c):5d} matches", flush=True)
    return pd.concat(frames, ignore_index=True)


def metrics(df, prefix=""):
    p = df[[prefix + "ph", prefix + "pd", prefix + "pa"]].values
    p = np.clip(p, 1e-9, 1)
    o = np.stack([df.hg > df.ag, df.hg == df.ag, df.hg < df.ag], axis=1).astype(float)
    ll = -(o * np.log(p)).sum(1).mean()
    brier = ((p - o) ** 2).sum(1).mean()
    cp, co = np.cumsum(p, 1)[:, :2], np.cumsum(o, 1)[:, :2]
    rps = (0.5 * ((cp - co) ** 2).sum(1)).mean()
    acc = (p.argmax(1) == o.argmax(1)).mean()
    return {"n": len(df), "logloss": ll, "brier": brier, "rps": rps, "acc": acc}


def calibration(df, bins=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01)):
    p = np.concatenate([df.ph, df.pd, df.pa])
    o = np.concatenate([df.hg > df.ag, df.hg == df.ag, df.hg < df.ag]).astype(float)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum() >= 30:
            out.append((f"{lo:.1f}-{min(hi, 1):.1f}", int(m.sum()), p[m].mean(), o[m].mean()))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def precision_table(df, thresholds=(0.5, 0.6, 0.65, 0.7, 0.75, 0.8)):
    """Hit rate of the model's top pick when its probability >= threshold (rows: thr, n, share, hit, lo, hi)."""
    p = df[["ph", "pd", "pa"]].values
    top, conf = p.argmax(1), p.max(1)
    out_ = np.where(df.hg.values > df.ag.values, 0, np.where(df.hg.values == df.ag.values, 1, 2))
    rows = []
    for t in thresholds:
        m = conf >= t
        k, n = int((top[m] == out_[m]).sum()), int(m.sum())
        lo, hi = wilson(k, n)
        rows.append((t, n, m.mean(), k / n if n else float("nan"), lo, hi))
    return rows


def run(matches, seasons, halflife, reg, leagues=None, model_cls=DixonColes, model_kwargs=None):
    leagues = leagues or sorted(matches.league.unique())
    frames = [walk_forward(matches, lg, seasons, halflife, reg, model_cls=model_cls, model_kwargs=model_kwargs)
              for lg in leagues]
    return pd.concat([f for f in frames if len(f)], ignore_index=True)


# ============================================================ web page
HTML_TEMPLATE = r'''<!doctype html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>منصة تحليل كرة القدم | توقعات وإحصائيات</title>
<style>
:root{--bg:#f4f6f9;--card:#ffffff;--ink:#131923;--muted:#566173;--line:#dfe4ec;--home:#1f5fd0;--draw:#8d97a8;--away:#d4561f;--ok:#14733f;--okbg:#e3f4ea;--warn:#8a5a00;--warnbg:#fff3d6;--chip:#eaeef5;--accent:#131923}
@media (prefers-color-scheme:dark){:root{--bg:#0e1218;--card:#161b24;--ink:#e9edf3;--muted:#9ba6b6;--line:#262e3b;--home:#6ea4ff;--draw:#7a8496;--away:#ff9362;--ok:#58cc8c;--okbg:#14301f;--warn:#e8bd5a;--warnbg:#33290f;--chip:#212937;--accent:#e9edf3}}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,"Segoe UI",Tahoma,Arial,sans-serif;line-height:1.5}
.wrap{max-width:1080px;margin:0 auto;padding:18px 16px 48px}
h1{font-size:1.5rem;margin:0 0 2px}
.sub{color:var(--muted);font-size:.86rem;margin:0 0 12px}
.strip{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;margin-bottom:12px;font-size:.92rem}
.strip b{font-weight:700}
.warn{background:var(--warnbg);color:var(--warn);border-color:transparent}
.tabs{display:flex;gap:4px;margin:12px 0 10px;padding:4px;background:var(--chip);border-radius:12px}
button,select,input{font:inherit;color:inherit}
.tab{flex:1;border:0;background:transparent;padding:9px 8px;border-radius:9px;cursor:pointer;font-weight:600;font-size:.92rem}
.tab[aria-pressed=true]{background:var(--accent);color:var(--bg);border-color:var(--accent)}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
.lgrow{flex-wrap:nowrap;overflow-x:auto;padding-bottom:6px;scrollbar-width:thin;-webkit-overflow-scrolling:touch}
.lgrow .chip{flex:0 0 auto;white-space:nowrap}
.chip{border:1px solid var(--line);background:var(--card);padding:5px 12px;border-radius:999px;cursor:pointer;font-size:.88rem}
.chip[aria-pressed=true]{border-color:var(--accent);font-weight:700}
input[type=search],select{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 10px}
input[type=search]{flex:1;min-width:150px}
h2{font-size:1rem;color:var(--muted);margin:22px 0 8px;font-weight:600}
#list{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,340px),1fr));gap:10px;align-items:start}
#list>.strip,#list>.empty,#list>h2{grid-column:1/-1}
#list>h2{margin:14px 0 0}
.m{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 14px;min-width:0}
.mh{display:flex;justify-content:space-between;align-items:center;gap:8px;color:var(--muted);font-size:.8rem;margin-bottom:6px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.kc{border:1px solid var(--line);border-radius:999px;padding:2px 10px;font-size:.8rem;background:var(--chip)}
.kc .k{color:var(--muted)}
details.dt>summary{cursor:pointer;color:var(--muted);font-size:.84rem;margin-top:10px;padding:6px 0 0;border-top:1px dashed var(--line);list-style:none}
details.dt>summary::-webkit-details-marker{display:none}
details.dt>summary::before{content:"+ ";font-weight:700}
details.dt[open]>summary::before{content:"− "}
details.warn>summary{cursor:pointer;font-weight:700}
.wi{margin-top:8px;font-weight:400}
.meta{display:flex;justify-content:space-between;color:var(--muted);font-size:.8rem;margin-bottom:6px}
.teams{display:flex;justify-content:space-between;gap:8px;font-weight:700;direction:ltr;margin-bottom:8px}
.teams .vs{color:var(--muted);font-weight:400;font-size:.85rem}
.bar{display:flex;direction:ltr;height:10px;border-radius:6px;overflow:hidden;background:var(--chip)}
.bar i{display:block;height:100%}
.bar .h{background:var(--home)}.bar .d{background:var(--draw)}.bar .a{background:var(--away)}
.nums{display:flex;direction:ltr;justify-content:space-between;font-size:.82rem;color:var(--muted);margin-top:5px}
.nums b{color:var(--ink)}
.n{unicode-bidi:isolate;direction:rtl}
.ex{margin-top:8px;padding-top:2px;display:grid;gap:3px;font-size:.84rem}
.ex div{display:grid;grid-template-columns:7.2rem 1fr;gap:8px;align-items:baseline}
.ex .k{color:var(--muted)}
.ex bdi{white-space:nowrap}
.ex .note{display:block;font-size:.76rem;margin-bottom:6px}
.ex .na{color:var(--muted);font-style:italic}
.tag.no{background:var(--warnbg);color:var(--warn)}
.gtab{width:100%;border-collapse:collapse;margin-top:6px;font-size:.86rem}
.gtab td,.gtab th{padding:3px 6px;text-align:right;border-bottom:1px solid var(--line)}
.pick{margin-top:8px;font-size:.92rem;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.tag{background:var(--okbg);color:var(--ok);border-radius:999px;padding:1px 10px;font-size:.78rem;font-weight:700}
.tn{display:inline-flex;align-items:center;gap:7px;min-width:0}
.lg{width:26px;height:26px;flex:none;object-fit:contain}
.lg.ph{display:inline-grid;place-items:center;border-radius:50%;background:var(--line,#ddd);color:var(--muted);font-size:.62rem;font-weight:700}
.lg.ph.hid{display:none}
.tf{display:flex;direction:ltr;justify-content:space-between;gap:10px;margin:-2px 0 8px;font-size:.76rem;color:var(--muted)}
.tf>div{display:flex;flex-direction:column;gap:3px;min-width:0}
.tf>div:last-child{align-items:flex-end}
.fm{display:flex;gap:3px}
.fm i{font-style:normal;width:1.35rem;height:1.35rem;border-radius:5px;display:inline-flex;align-items:center;justify-content:center;font-size:.7rem;font-weight:700;color:#fff}
.fm .W{background:var(--ok)}.fm .D{background:var(--draw)}.fm .L{background:var(--away)}
.mkr{margin-top:10px;padding-top:8px;border-top:1px dashed var(--line)}
.mkh{font-size:.76rem;color:var(--muted);margin:6px 0 4px}
.mkh.na{font-style:italic;margin-top:10px}
.bar.sm{height:6px;opacity:.8}
.dl{display:block;font-size:.7rem;color:var(--muted)}
.abs{margin-top:4px;font-size:.8rem;color:var(--warn)}
.share{border:1px solid var(--line);background:var(--chip);border-radius:8px;padding:2px 10px;font-size:.78rem;cursor:pointer;margin-inline-start:auto}
.rec{display:grid;gap:6px;font-size:.9rem}
.rec .big{font-size:1.6rem;font-weight:800}
.ok{color:var(--ok);font-weight:700}.bad{color:var(--away);font-weight:700}
.empty{text-align:center;color:var(--muted);padding:28px 8px}
.foot{color:var(--muted);font-size:.8rem;margin-top:26px;border-top:1px solid var(--line);padding-top:12px}
@media (max-width:480px){.wrap{padding:14px 12px 40px}h1{font-size:1.25rem}}
</style>
</head>
<body>
<div class="wrap">
  <h1>منصة تحليل كرة القدم</h1>
  <p class="sub" id="sub"></p>
  <div id="warnings"></div>
  <div class="tabs" role="group" aria-label="نوع العرض">
    <button class="tab" data-tab="all" aria-pressed="true">الماتشات</button>
    <button class="tab" data-tab="high" aria-pressed="false">مرتفعة الثقة</button>
    <button class="tab" data-tab="rec" aria-pressed="false">سجل التوقعات</button>
  </div>
  <div class="strip" id="stats" hidden></div>
  <div class="row lgrow" id="leagues"></div>
  <div class="row">
    <input type="search" id="q" placeholder="ابحث عن فريق" aria-label="ابحث عن فريق">
    <select id="day" aria-label="الفترة"><option value="ALL">كل الأيام</option><option value="today">النهارده</option><option value="tomorrow">بكرة</option></select>
    <select id="sort" aria-label="الترتيب"><option value="time">ترتيب بالوقت</option><option value="conf">ترتيب بالثقة</option></select>
    <label id="thrBox" hidden>الحد الأدنى للثقة
      <select id="thr"></select>
    </label>
  </div>
  <div id="list"></div>
  <p class="foot" id="foot"></p>
</div>
<script>
const D = __DATA__;
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct = x => Math.round(x * 100);
const L = t => `<bdi dir="ltr">${t}</bdi>`;
const shortFmt = new Intl.DateTimeFormat('ar-EG-u-nu-latn', {day: 'numeric', month: 'long'});
const shortDate = d => shortFmt.format(new Date(d + 'T12:00:00'));
const stampFmt = new Intl.DateTimeFormat('ar-EG-u-nu-latn', {day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit'});
const MIN_SHOW = 0.50;   // matches whose top outcome is below this are too close to call and are not shown
const state = {tab: 'all', league: 'ALL', q: '', thr: D.threshold, day: 'ALL', sort: 'time'};
const isoDay = off => { const d = new Date(); d.setDate(d.getDate() + off); return d.toLocaleDateString('en-CA'); };
const fmt = new Intl.DateTimeFormat('ar-EG-u-nu-latn', {weekday: 'long', day: 'numeric', month: 'long'});
const dayLabel = d => fmt.format(new Date(d + 'T12:00:00'));
const pickLabel = f => f.pick === 0 ? 'فوز ' + f.home : f.pick === 2 ? 'فوز ' + f.away : 'تعادل';

function visible() {
  const q = state.q.trim().toLowerCase();
  let rows = D.fixtures.filter(f => f.conf >= MIN_SHOW - 1e-9 &&
    (state.league === 'ALL' || f.league === state.league) &&
    (!q || (f.home + ' ' + f.away).toLowerCase().includes(q)) &&
    (state.day === 'ALL' || f.date === isoDay(state.day === 'today' ? 0 : 1)));
  if (state.sort === 'conf') rows = rows.slice().sort((a, b) => b.conf - a.conf);
  if (state.tab === 'high') rows = rows.filter(f => f.conf >= state.thr - 1e-9 && tested(f, state.thr)).sort((a, b) => b.conf - a.conf);
  return rows;
}

const f1 = x => L(x.toFixed(1));
function gstat(f, thr) {
  const g = D.stats && D.stats.groups[D.leagues[f.league].group];
  return g && g.rows[(thr || D.threshold).toFixed(2)];
}
const tested = (f, thr) => { const r = gstat(f, thr); return !!(r && r.n >= 30 && r.hit >= 0.75); };
function line(label, body) { return `<div><span class="k">${label}</span><span>${body}</span></div>`; }
function overs(o, keys) { return keys.map(k => L(k + ' = ' + pct(o[k]) + '%')).join(' · '); }
const pair = (h, a) => `<bdi dir="ltr">${h.toFixed(1)} - ${a.toFixed(1)}</bdi>`;
function extras(f) {
  const g = f.goals;
  let h = line('الأهداف المتوقعة', `${pair(g.h, g.a)} (إجمالي ${f1(g.total)})`);
  h += line('أهداف أكتر من', overs({'1.5': g.o15, '2.5': g.o25, '3.5': g.o35}, ['1.5', '2.5', '3.5']));
  h += line('الاتنين يسجلوا', L(pct(g.btts) + '%'));
  h += f.corners ? line('الركنيات', `${pair(f.corners.home, f.corners.away)} (إجمالي ${f1(f.corners.total)})<br>أكتر من: ${overs(f.corners.over, ['8.5', '9.5', '10.5'])}`)
                 : '<div><span class="k">الركنيات</span><span class="na">مفيش بيانات للمسابقة دي</span></div>';
  h += f.yellow ? line('الإنذارات الصفراء', `${pair(f.yellow.home, f.yellow.away)} (إجمالي ${f1(f.yellow.total)})<br>أكتر من: ${overs(f.yellow.over, ['2.5', '3.5', '4.5'])}`)
                : '<div><span class="k">الإنذارات</span><span class="na">مفيش بيانات للمسابقة دي</span></div>';
  return h;
}
function tname(n) {
  const u = D.logos && D.logos[n];
  const ini = esc(Array.from(n.replace(/[^\p{L}\s]/gu, '').trim()).slice(0, 2).join('').toUpperCase());
  const badge = `<span class="lg ph" aria-hidden="true">${ini}</span>`;
  const img = u ? `<img class="lg" src="${esc(u)}" alt="" loading="lazy" referrerpolicy="no-referrer" onerror="this.style.display='none';this.nextElementSibling.classList.remove('hid')">` : '';
  return `<span class="tn">${u ? img + badge.replace('lg ph', 'lg ph hid') : badge}<bdi>${esc(n)}</bdi></span>`;
}
const FL = {W: 'ف', D: 'ت', L: 'خ'};
function teamBox(t, comp) {
  if (!t) return '<div></div>';
  const lgName = t.lg && D.leagues[t.lg] ? D.leagues[t.lg].name : '';
  const cup = t.lg && t.lg !== comp;
  const rank = t.rank ? `<span dir="rtl">${cup ? esc(lgName) + ': ' : ''}المركز ${L(t.rank)} من ${L(t.n)} · ${L(t.pts)} نقطة · لعب ${L(t.pl)}</span>` : (lgName ? `<span dir="rtl">${esc(lgName)}: الترتيب مش متاح</span>` : '');
  const fm = t.form.length ? `<div class="fm" aria-label="آخر ${t.form.length} نتايج">${t.form.map(m => `<i class="${m.r}" title="${esc(m.s + (m.h ? ' ضد ' : ' عند ') + m.o + ' (' + m.d + ')')}">${FL[m.r]}</i>`).join('')}</div>` : '';
  return `<div>${rank}${fm}</div>`;
}
function dlt(m, k) {
  const d = Math.round((m - k) * 100);
  return d === 0 ? '' : `<small class="dl" title="فرق النموذج عن السوق">نموذجي <bdi dir="ltr">${d > 0 ? '+' : '-'}${Math.abs(d)}</bdi></small>`;
}
function card(f, showDate) {
  const [h, d, a] = f.p.map(pct);
  const strong = f.conf >= state.thr - 1e-9 && state.tab === 'high' || (state.tab === 'all' && f.conf >= D.threshold - 1e-9);
  const kc = (k, v) => `<span class="kc"><span class="k">${k}</span> <b>${L(v)}</b></span>`;
  const chips = kc('النتيجة', f.goals.score[0] + '-' + f.goals.score[1]) + kc('أهداف', f.goals.point.mode) +
    (f.corners ? kc('ركنيات', f.corners.point.mode) : '') + (f.yellow ? kc('إنذارات', f.yellow.point.mode) : '');
  const tag = strong ? (tested(f) ? '<span class="tag">ثقة عالية</span>' : '<span class="tag no">ثقة عالية (مسابقة مش مختبرة)</span>') : '';
  const mk = f.mk ? `<div class="mkr" aria-label="نسب السوق">
      <div class="mkh">نسب السوق (بعد شيل هامش المراهنات)</div>
      <div class="bar sm" role="img" aria-label="السوق: صاحب الأرض ${pct(f.mk[0])}% تعادل ${pct(f.mk[1])}% الضيف ${pct(f.mk[2])}%">
        <i class="h" style="width:${f.mk[0] * 100}%"></i><i class="d" style="width:${f.mk[1] * 100}%"></i><i class="a" style="width:${f.mk[2] * 100}%"></i></div>
      <div class="nums"><span class="n">صاحب الأرض <b dir="ltr">${pct(f.mk[0])}%</b>${dlt(f.p[0], f.mk[0])}</span><span class="n">تعادل <b dir="ltr">${pct(f.mk[1])}%</b>${dlt(f.p[1], f.mk[1])}</span><span class="n">الضيف <b dir="ltr">${pct(f.mk[2])}%</b>${dlt(f.p[2], f.mk[2])}</span></div>
    </div>` : '<div class="mkh na">نسب السوق: مش متاحة للماتش ده</div>';
  const ab = f.abs ? ['h', 'a'].filter(k => f.abs[k].length).map(k => `<div class="abs">غايبين من <bdi>${esc(k === 'h' ? f.home : f.away)}</bdi> — <bdi dir="ltr">${f.abs[k].map(esc).join(', ')}</bdi></div>`).join('') : '';
  return `<article class="m">
    <div class="mh"><span>${esc(D.leagues[f.league].name)}${showDate ? ' · ' + esc(dayLabel(f.date)) : ''}</span>${tag}</div>
    <div class="teams">${tname(f.home)}<span class="vs">ضد</span>${tname(f.away)}</div>
    ${f.tm ? `<div class="tf">${teamBox(f.tm.h, f.league)}${teamBox(f.tm.a, f.league)}</div>` : ''}
    <div class="bar" role="img" aria-label="فوز صاحب الأرض ${h}% تعادل ${d}% فوز الضيف ${a}%">
      <i class="h" style="width:${f.p[0] * 100}%"></i><i class="d" style="width:${f.p[1] * 100}%"></i><i class="a" style="width:${f.p[2] * 100}%"></i></div>
    <div class="nums"><span class="n">صاحب الأرض <b dir="ltr">${h}%</b></span><span class="n">تعادل <b dir="ltr">${d}%</b></span><span class="n">الضيف <b dir="ltr">${a}%</b></span></div>
    ${mk}
    <div class="pick"><span>الأرجح: <b><bdi>${esc(pickLabel(f))}</bdi></b> ${L(pct(f.conf) + '%')}</span><button class="share" data-share="${esc(f.home + ' ضد ' + f.away + ': ' + pickLabel(f) + ' ' + pct(f.conf) + '%')}">نسخ</button></div>
    <div class="chips" aria-label="الأرقام الأرجح">${chips}</div>
    <details class="dt"><summary>تفاصيل أكتر</summary>${ab}<div class="ex">${keyNumbers(f)}${extras(f)}</div></details>
  </article>`;
}

function keyNumbers(f) {
  const G = f.goals.point, rg = (p) => p.lo === p.hi ? L(p.lo) : L(p.lo + '-' + p.hi);
  const cell = (name, p, unit) => `<div><span class="k">${name}</span><span><b>${L(p.mode)}</b> ${unit} <span class="k">(احتمال الرقم ده بالظبط ${L(pct(p.p_mode) + '%')} · المدى المرجّح ${rg(p)})</span></span></div>`;
  return `<div><span class="k">النتيجة الأرجح</span><span><b>${L(f.goals.score[0] + ' - ' + f.goals.score[1])}</b> <span class="k">(احتمالها ${L(pct(f.goals.score[2]) + '%')})</span></span></div>` +
    cell('الأهداف', G, 'هدف') + (f.corners ? cell('الركنيات', f.corners.point, 'ركنية') : '') + (f.yellow ? cell('الإنذارات', f.yellow.point, 'إنذار') : '') +
    '<div class="k note">الرقم الأرجح هو الأكتر احتمالًا، مش مضمون. المدى هو اللي النتيجة بتقع فيه في حوالي 80 إلى 85% من الحالات (حسب الاختبار).</div>';
}

function recordHtml() {
  const R = D.record || {};
  if (!R.logged) return '<div class="empty">السجل لسه فاضي. أول توقعات هتتسجل في التحديث الجاي، وبعد ما الماتشات تتلعب هتظهر هنا نسبة الصح الحقيقية.</div>';
  const names = {top5: 'الخمس دوريات الكبرى', tier2: 'الدرجة الثانية', other: 'تركيا والبرتغال وهولندا', saudi: 'الدوري السعودي', cups: 'البطولات الأوروبية'};
  let h = `<div class="strip rec"><div>توقعات اتسجلت <b>قبل</b> الماتشات وتم تصحيحها بعد النتيجة. بدأ السجل ${esc(shortDate(R.since))}.</div>
    <div>مسجّل: ${L(R.logged)} · اتلعب: ${L(R.scored)} · لسه مستني: ${L(R.pending)}</div>`;
  if (!R.scored) return h + '<div>مفيش ماتش اتلعب لسه، فمفيش نسبة نعرضها.</div></div>';
  h += `<div class="big">${L((R.hit * 100).toFixed(1) + '%')}</div><div>نسبة الصح على كل الماتشات المصحّحة (${L(R.scored)} ماتش)${R.scored < 100 ? '. العينة صغيرة لسه، فالنسبة ممكن تتغير كتير' : ''}</div>`;
  if (R.hi && R.hi.n) h += `<div>الماتشات اللي ثقتها ${L(pct(D.threshold) + '%')} أو أكتر: <b>${L((R.hi.hit * 100).toFixed(1) + '%')}</b> صح من ${L(R.hi.n)} ماتش${R.hi.n < 50 ? ' (عينة صغيرة)' : ''}</div>`;
  h += '<table class="gtab"><tr><th>المسابقات</th><th>صح</th><th>ماتشات</th><th>ثقة عالية</th></tr>' +
    Object.entries(R.groups || {}).map(([g, v]) => `<tr><td>${esc(names[g] || g)}</td><td>${L((v.hit * 100).toFixed(1) + '%')}</td><td>${L(v.n)}</td><td>${v.n_hi ? L(v.n_hi) + ' ماتش، ' + L((v.hit_hi * 100).toFixed(0) + '%') + ' صح' : '-'}</td></tr>`).join('') + '</table>';
  if (R.market) h += `<div>مقارنة بالسوق على ${L(R.market.n)} ماتش: النموذج ${L((R.market.model_hit * 100).toFixed(1) + '%')} صح، السوق ${L((R.market.market_hit * 100).toFixed(1) + '%')} صح. الخطأ اللوغاريتمي (الأقل أحسن): النموذج ${L(R.market.model_ll)} والسوق ${L(R.market.market_ll)}.</div>`;
  if (R.goals) h += `<div>إجمالي الأهداف على ${L(R.goals.n)} ماتش: الرقم الأرجح طلع صح بالظبط في ${L((R.goals.exact * 100).toFixed(0) + '%')}، والمدى المرجّح غطّى ${L((R.goals.in_range * 100).toFixed(0) + '%')}، ومتوسط الغلط ${L(R.goals.mae)} هدف.</div>`;
  h += '</div>';
  if (R.recent && R.recent.length) h += '<h2>آخر الماتشات المصحّحة</h2>' + R.recent.map(r => {
    const lab = x => x === 0 ? 'فوز ' + r.home : x === 2 ? 'فوز ' + r.away : 'تعادل';
    return `<div class="m"><div class="meta"><span>${esc((D.leagues[r.league] || {}).name || r.league)}</span><span>${esc(shortDate(r.date))}</span></div>
      <div class="teams"><bdi>${esc(r.home)}</bdi><span class="vs">ضد</span><bdi>${esc(r.away)}</bdi></div>
      <div class="pick"><span>توقّعنا: <b><bdi>${esc(lab(r.pick))}</bdi></b> ${L(pct(r.conf) + '%')}</span><span>حصل: <bdi>${esc(lab(r.result))}</bdi></span>
      <span class="${r.pick === r.result ? 'ok' : 'bad'}">${r.pick === r.result ? 'صح' : 'غلط'}</span></div></div>`; }).join('');
  return h;
}

function render() {
  const isRec = state.tab === 'rec';
  ['#leagues', '#q', '#day', '#sort'].forEach(s => { $(s).hidden = isRec; });
  const rows = isRec ? [] : visible();
  let html = '';
  if (isRec) {
    html = recordHtml();
  } else if (!rows.length) {
    html = `<div class="empty">${state.tab === 'high' ? 'مفيش ماتشات توصل لحد الثقة ده في الفترة دي. ده طبيعي، الماتشات دي قليلة.' : 'مفيش ماتشات مطابقة.'}</div>`;
  } else if (state.tab === 'high' || state.sort === 'conf') {
    html = rows.map(f => card(f, true)).join('');
  } else {
    let cur = '';
    for (const f of rows) {
      if (f.date !== cur) { cur = f.date; html += `<h2>${esc(dayLabel(cur))}</h2>`; }
      html += card(f, false);
    }
  }
  $('#list').innerHTML = html;
  const strip = $('#stats');
  if (state.tab === 'high') {
    strip.hidden = false;
    const key = state.thr.toFixed(2);
    const names = {top5: 'الخمس دوريات الكبرى', tier2: 'الدرجة الثانية', other: 'تركيا والبرتغال وهولندا', saudi: 'الدوري السعودي', cups: 'البطولات الأوروبية'};
    let t = '';
    if (D.stats) {
      for (const [g, v] of Object.entries(D.stats.groups)) {
        const r = v.rows[key];
        t += r && r.n >= 30
          ? `<tr><td>${esc(names[g] || g)}${r.hit < 0.75 ? ' (مستبعدة من القايمة دي)' : ''}</td><td>${L((r.hit * 100).toFixed(1) + '%')}</td><td>${L(pct(r.lo) + '–' + pct(r.hi) + '%')}</td><td>${L(r.n)} من ${L(v.n)}</td></tr>`
          : `<tr><td>${esc(names[g] || g)}</td><td colspan="3">عينة اختبار صغيرة، مش بنعرضها</td></tr>`;
      }
    }
    const hidden = D.fixtures.filter(f => f.conf >= state.thr - 1e-9 && !tested(f, state.thr)).length;
    strip.innerHTML = D.stats
      ? `نسبة صحة التوقعات اللي ثقتها <b>${L(pct(state.thr) + '%')}</b> أو أكتر، مقاسة على ماتشات النموذج ماشافهاش قبل التوقع:<table class="gtab"><tr><th>المسابقات</th><th>كانت صح</th><th>المدى المحتمل</th><th>عدد الماتشات</th></tr>${t}</table>
         دي نسب تاريخية مش ضمان لأي ماتش بعينه. ثقة عالية مش معناها ربح، لأن أسعار الماتشات دي عند شركات المراهنات قصيرة أصلًا.${hidden ? ` ${L(hidden)} ماتش بثقة عالية في مسابقات نسبتها التاريخية أقل من 75% (أو لسه مش مختبرة) اتشالوا من تبويب مرتفعة الثقة (بتظهر في تبويب الماتشات).` : ''}`
      : 'شغّل أمر backtest مرة واحدة عشان تظهر هنا نسبة نجاح التوقعات دي تاريخيًا.';
  } else {
    strip.hidden = true;
  }
  $('#thrBox').hidden = state.tab !== 'high';
  document.querySelectorAll('.tab').forEach(b => b.setAttribute('aria-pressed', b.dataset.tab === state.tab));
  document.querySelectorAll('.chip').forEach(b => b.setAttribute('aria-pressed', b.dataset.league === state.league));
}

function init() {
  const shown = D.fixtures.filter(f => f.conf >= MIN_SHOW - 1e-9).length;
  const sure = D.fixtures.filter(f => f.conf >= D.threshold - 1e-9 && tested(f, D.threshold)).length;
  $('#sub').innerHTML = `اتحدّث ${stampFmt.format(new Date(D.generated))} · ${L(shown)} ماتش من ${shortDate(D.from)} لـ ${shortDate(D.to)} (اتشال ${L(D.fixtures.length - shown)} ماتش نتيجته مش واضحة، أرجح نتيجة فيه أقل من ${L(pct(MIN_SHOW) + '%')}) · ${L(sure)} منهم مرتفع الثقة`;
  const stale = Object.values(D.leagues).filter(l => l.n_fix > 0 && l.age > (l.cup ? 40 : 14));
  const nodata = Object.values(D.leagues).filter(l => l.n_fix === 0);
  if (stale.length) {
    const byDate = {};
    stale.forEach(l => { (byDate[l.last] = byDate[l.last] || []).push('<bdi>' + esc(l.name) + '</bdi>'); });
    $('#warnings').innerHTML = `<div class="strip warn"><b>انتبه:</b> آخر نتايج متاحة قديمة، فتوقعات المسابقات دي أقل موثوقية لحد ما التحديث يشتغل: ${Object.entries(byDate).map(([d, n]) => n.join('، ') + ' (لحد ' + shortDate(d) + ')').join('، ')}.</div>`;
  }
  if (nodata.length) {
    $('#warnings').innerHTML += `<div class="strip warn">مفيش ماتشات جاية متاحة دلوقتي لـ: ${nodata.map(l => '<bdi>' + esc(l.name) + '</bdi>').join('، ')} (يا إما مفيش ماتشات في الفترة دي، يا إما المصدر ماوصلش لها).</div>`;
  }
  const wbox = $('#warnings');
  if (wbox.children.length) {
    const n = wbox.children.length;
    wbox.innerHTML = `<details class="strip warn"><summary>تنبيهات عن البيانات (${L(n)})</summary>${wbox.innerHTML.split('class="strip warn"').join('class="wi"')}</details>`;
  }
  const lg = ['<button class="chip" data-league="ALL" aria-pressed="true">كل الدوريات</button>']
    .concat(Object.keys(D.leagues).filter(k => D.fixtures.some(f => f.league === k && f.conf >= MIN_SHOW - 1e-9)).map(k => `<button class="chip" data-league="${esc(k)}" aria-pressed="false">${esc(D.leagues[k].name)}</button>`));
  $('#leagues').innerHTML = lg.join('');
  $('#thr').innerHTML = [0.60, 0.65, 0.70, 0.75, 0.80].map(t => `<option value="${t}"${Math.abs(t - D.threshold) < 1e-9 ? ' selected' : ''}>${pct(t)}%</option>`).join('');
  document.querySelectorAll('.tab').forEach(b => b.onclick = () => { state.tab = b.dataset.tab; render(); });
  $('#leagues').onclick = e => { const b = e.target.closest('.chip'); if (b) { state.league = b.dataset.league; render(); } };
  $('#day').onchange = e => { state.day = e.target.value; render(); };
  $('#sort').onchange = e => { state.sort = e.target.value; render(); };
  $('#list').onclick = e => {
    const b = e.target.closest('.share'); if (!b) return;
    const t = b.dataset.share + ' (توقع إحصائي مش ضمان)';
    try { navigator.clipboard.writeText(t).then(() => { b.textContent = 'اتنسخ'; }, () => { b.textContent = t; }); } catch (err) { b.textContent = t; }
  };
  $('#q').oninput = e => { state.q = e.target.value; render(); };
  $('#thr').onchange = e => { state.thr = parseFloat(e.target.value); render(); };
  $('#foot').textContent = 'دي تقديرات إحصائية من نموذج مبني على نتايج الماتشات السابقة (فوز/تعادل/خسارة) مع xG وغيابات اللاعبين للدوري الإنجليزي. ف=فوز، ت=تعادل، خ=خسارة (آخر 5 نتايج بالترتيب من الأقدم للأحدث). الترتيب محسوب من النتايج المتاحة، فلو فيه ماتشات ناقصة ممكن يختلف عن الجدول الرسمي. الأهداف والركنيات والإنذارات تقديرات إحصائية عن متوسطات الفرق، وبتتغير كتير من ماتش للتاني، فاعتبرها مؤشر مش توقع دقيق. مش ضمان، ومش نصيحة مراهنة. راجع أخبار الفريق والتشكيل قبل الماتش.';
  render();
}
init();
</script>
</body>
</html>
'''


def _fixture_pool(matches, fixtures, start, end):
    """Upcoming, not-yet-played fixtures in the window (de-duplicated across the two fixture sources)."""
    if fixtures is None or not len(fixtures):
        return pd.DataFrame(columns=["date", "home", "away", "league"])
    fx = fixtures[(fixtures.date >= start) & (fixtures.date <= end)].copy()
    fx = fx.drop_duplicates(["league", "home", "away", "date"])
    # the same match listed on two dates by two sources: keep one per (league, home, away) within 3 days
    fx = fx.sort_values("date")
    keep, seen = [], {}
    for r in fx.itertuples():
        k = (r.league, r.home, r.away)
        if k in seen and (r.date - seen[k]).days <= 3:
            keep.append(False)
        else:
            keep.append(True)
            seen[k] = r.date
    fx = fx[keep]
    played = {}
    for r in matches[matches.date >= start - pd.Timedelta(days=400)].itertuples():
        played.setdefault((r.league, r.home, r.away), []).append(r.date)
    ok = [not any(abs((r.date - d).days) <= 3 for d in played.get((r.league, r.home, r.away), [])) for r in fx.itertuples()]
    return fx[ok]


def _season_start(last):
    y = last.year if last.month >= 7 else last.year - 1
    return pd.Timestamp(year=y, month=7, day=1)


def _standings(matches, lg):
    """{team: (rank, played, points)} for the current season of a domestic league, from the results we have."""
    d = matches[matches.league == lg]
    if not len(d):
        return {}
    d = d[d.date >= _season_start(d.date.max())]
    t = {}
    for r in d.itertuples():
        for team, gf, ga in ((r.home, r.hg, r.ag), (r.away, r.ag, r.hg)):
            x = t.setdefault(team, [0, 0, 0, 0])      # played, points, gd, gf
            x[0] += 1
            x[1] += 3 if gf > ga else 1 if gf == ga else 0
            x[2] += gf - ga
            x[3] += gf
    order = sorted(t, key=lambda k: (-t[k][1], -t[k][2], -t[k][3], k))
    return {k: (i + 1, t[k][0], t[k][1]) for i, k in enumerate(order)}


def _team_form(matches, team, today, n=5):
    """Last n results (any competition) of a team, oldest first."""
    d = matches[((matches.home == team) | (matches.away == team)) & (matches.date <= today)].sort_values("date").tail(n)
    out = []
    for r in d.itertuples():
        home = r.home == team
        gf, ga = (r.hg, r.ag) if home else (r.ag, r.hg)
        out.append({"r": "W" if gf > ga else "D" if gf == ga else "L", "s": f"{int(gf)}-{int(ga)}",
                    "o": r.away if home else r.home, "h": bool(home), "d": str(r.date.date()), "lg": r.league})
    return out


def _load_odds(data_dir):
    p = os.path.join(data_dir, "espn_odds.csv")
    if not os.path.exists(p):
        return {}
    d = pd.read_csv(p, parse_dates=["date"])
    out = {}
    for r in d.itertuples():
        out.setdefault((r.league, r.home, r.away), []).append((r.date, [round(r.ph, 4), round(r.pd, 4), round(r.pa, 4)]))
    return out


def _market_for(odds, league, home, away, date):
    for d, p in odds.get((league, home, away), []):
        if abs((d - date).days) <= 2:
            return p
    return None


def _group_stats(h, thresholds=(0.6, 0.65, 0.7, 0.75, 0.8)):
    groups = {}
    for g, d in h.groupby("grp"):
        groups[g] = {"n": int(len(d)), "rows": {
            f"{t:.2f}": {"n": n, "share": round(float(sh), 4), "hit": round(float(hit), 4),
                         "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
            for t, n, sh, hit, lo, hi in precision_table(d, thresholds) if n}}
    return {"n": int(len(h)), "groups": groups}


def cmd_site(a):
    """Write a self-contained predictions page (all matches + a high-confidence tab) and a JSON copy."""
    matches, team_league, fixtures = load_data(a.data, a.extra, with_fixtures=True)
    start = pd.Timestamp(a.start).normalize() if a.start else pd.Timestamp.today().normalize()
    end = start + pd.Timedelta(days=a.days)
    fa = load_absences(a.absences, matches, team_league)
    inj_w, inj_who = load_injuries(a.data)
    for t, w in inj_w.items():
        fa[t] = fa.get(t, 0.0) + w
    odds = _load_odds(a.data)
    logo_all = {}
    lp = os.path.join(a.data, "espn_logos.csv")
    if os.path.exists(lp):
        try:
            ld = pd.read_csv(lp).dropna()
            logo_all = dict(zip(ld.team, ld.url))
        except Exception:
            logo_all = {}
    tables = {lg: _standings(matches, lg) for lg in set(team_league.values())}
    form_cache = {}

    def team_info(team):
        if team not in form_cache:
            lg = team_league.get(team)
            st = tables.get(lg, {}).get(team) if lg else None
            form_cache[team] = {"lg": lg, "rank": st[0] if st else None, "pl": st[1] if st else None,
                                "pts": st[2] if st else None, "n": len(tables.get(lg, {})) if lg else 0,
                                "form": _team_form(matches, team, start)}
        return form_cache[team]
    eng = Engine(matches, load_stats(a.data))
    fx = _fixture_pool(matches, fixtures, start, end)
    rows, counts = [], {}
    for r in fx.itertuples():
        if r.league not in COMPS or not eng.known(r.league, r.home, r.away):
            continue
        try:
            o = eng.predict(r.league, r.home, r.away, fa.get(r.home, 0.0), fa.get(r.away, 0.0))
        except Exception as e:   # one bad fixture must not break the page
            print(f"  skipped {r.home} v {r.away}: {type(e).__name__}: {e}")
            continue
        g = o["goals"]
        row = {"date": str(r.date.date()), "league": r.league, "home": r.home, "away": r.away,
               "p": [round(float(x), 4) for x in o["p"]], "pick": o["pick"], "conf": round(o["conf"], 4),
               "goals": {"h": round(g["h"], 2), "a": round(g["a"], 2), "total": round(g["total"], 2),
                         "o15": round(g["over_1.5"], 3), "o25": round(g["over_2.5"], 3), "o35": round(g["over_3.5"], 3),
                         "btts": round(g["btts"], 3), "point": g["point"], "score": g["score"]},
               "corners": o["corners"], "yellow": o["yellow"]}
        row["tm"] = {"h": team_info(r.home), "a": team_info(r.away)}
        mk = _market_for(odds, r.league, r.home, r.away, r.date)
        if mk:
            row["mk"] = mk
        if inj_who.get(r.home) or inj_who.get(r.away):
            row["abs"] = {"h": inj_who.get(r.home, [])[:5], "a": inj_who.get(r.away, [])[:5]}
        rows.append(row)
        counts[r.league] = counts.get(r.league, 0) + 1
    rows.sort(key=lambda x: (x["date"], x["league"], x["home"]))
    used = {t for r in rows for t in (r["home"], r["away"])}
    logos = {t: logo_all[t] for t in used if t in logo_all}
    leagues = {}
    for lg, (en, ar, grp) in COMPS.items():
        last = matches[matches.league == lg].date.max() if (matches.league == lg).any() else None
        leagues[lg] = {"name": ar, "group": grp, "cup": lg in CUPS, "n_fix": counts.get(lg, 0),
                       "last": str(last.date()) if last is not None else None,
                       "age": int((start - last).days) if last is not None else 9999}
    stats = None
    pk = os.path.join(a.data, "backtest_v2.pkl")
    if os.path.exists(pk):
        stats = _group_stats(pd.read_pickle(pk))
    log = update_log(log_path(a.data), rows, matches, pd.Timestamp(os.environ.get("FM_TODAY") or pd.Timestamp.today().normalize()))
    record = log_stats(log, {lg: v[2] for lg, v in COMPS.items()}, float(a.threshold))
    payload = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "from": str(start.date()), "to": str(end.date()),
               "threshold": float(a.threshold), "leagues": leagues, "stats": stats, "record": record,
               "logos": logos, "injuries": bool(inj_who), "market": any("mk" in r for r in rows), "fixtures": rows}
    blob = json.dumps(payload, ensure_ascii=False, default=float).replace("</", "<\\/")
    out = a.out
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(HTML_TEMPLATE.replace("__DATA__", blob))
    with open(os.path.splitext(out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, default=float)
    try:
        log.to_csv(os.path.join(os.path.dirname(os.path.abspath(out)), "predictions_log.csv"), index=False)
    except OSError:
        pass
    strong = sum(1 for r in rows if r["conf"] >= a.threshold)
    print(f"Wrote {out}: {len(rows)} matches ({strong} at >= {a.threshold*100:.0f}% confidence), {start.date()} .. {end.date()}")
    for lg, l in leagues.items():
        tag = "no fixtures in window" if l["n_fix"] == 0 else ""
        if l["n_fix"] and l["age"] > (40 if l["cup"] else 14):
            tag = f"results end {l['last']} ({l['age']} days old) - run `update` / `espn`"
        if tag:
            print(f"  ! {COMPS[lg][0]}: {tag}")



# ======================================================================= CLI
import argparse
import unicodedata

def _norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", "", s).strip()


def _season_year(dates):
    return np.where(dates.dt.month >= 7, dates.dt.year, dates.dt.year - 1)


def merge_extra(matches, ex, team_league, near_days=None):
    """Add newer results (date,home,away,hg,ag[,league]); rows already in the base data are skipped.
    near_days: treat a row as already present if the same pairing exists within that many days (feeds with other time zones)."""
    ex = ex.copy()
    ex["date"] = pd.to_datetime(ex["date"])
    for c in ("home", "away"):
        ex[c] = ex[c].map(clean_name) if near_days is None else ex[c]
    if "league" not in ex.columns:
        ex["league"] = None
    ex["league"] = ex["league"].fillna(ex["home"].map(team_league))
    ex = ex.dropna(subset=["league", "hg", "ag"])
    ex["sy"] = _season_year(ex["date"])
    if near_days is None:
        have = set(zip(matches.home, matches.away, _season_year(matches["date"])))
        ex = ex[[k not in have for k in zip(ex.home, ex.away, ex.sy)]].drop_duplicates(["home", "away", "sy"], keep="last")
    else:
        recent = matches[matches.date >= ex.date.min() - pd.Timedelta(days=near_days + 1)]
        have = {}
        for r in recent.itertuples():
            have.setdefault((r.league, r.home, r.away), []).append(r.date)
        ex = ex[[not any(abs((r.date - d).days) <= near_days for d in have.get((r.league, r.home, r.away), []))
                 for r in ex.itertuples()]].drop_duplicates(["league", "home", "away", "date"], keep="last")
    ex["season"] = [f"{y}-{(y + 1) % 100:02d}" for y in ex["sy"]] if near_days is not None else "extra"
    out = pd.concat([matches, ex[["date", "home", "away", "hg", "ag", "league", "season"]]], ignore_index=True)
    return out.sort_values("date").reset_index(drop=True)


def load_data(data_dir, extra=None, with_fixtures=False):
    fetch(data_dir)                                         # clones only what is missing
    matches, fixtures = load_all(data_dir)
    team_league = {}
    for r in matches[~matches.league.isin(CUPS)].sort_values("date").itertuples():       # latest league wins
        team_league[r.home] = r.league
        team_league[r.away] = r.league
    for path in (os.path.join(data_dir, "extra_results.csv"), extra):   # cache from `update`, then --extra
        if path and os.path.exists(path):
            matches = merge_extra(matches, pd.read_csv(path), team_league)
    ep = os.path.join(data_dir, "espn_results.csv")          # fresher results + Saudi league + the UEFA cups
    if os.path.exists(ep):
        matches = merge_extra(matches, pd.read_csv(ep), team_league, near_days=3)
        for r in matches[matches.league == "SaudiPL"].itertuples():
            team_league[r.home] = r.league
            team_league[r.away] = r.league
    fp = os.path.join(data_dir, "espn_fixtures.csv")
    if os.path.exists(fp):
        ef = pd.read_csv(fp, parse_dates=["date"])
        ef["season"] = [f"{y}-{(y + 1) % 100:02d}" for y in _season_year(ef["date"])]
        fixtures = pd.concat([fixtures, ef], ignore_index=True) if len(fixtures) else ef
    matches = attach_enrichment(matches, data_dir)           # xG + lineup columns if `enrich` was run
    return (matches, team_league, fixtures) if with_fixtures else (matches, team_league)


def load_stats(data_dir):
    """Corner / yellow-card table (stats.csv from `enrich`, plus stats_extra.csv from `update`); None if absent."""
    parts = []
    for name in ("stats.csv", "stats_extra.csv"):
        p = os.path.join(data_dir, name)
        if os.path.exists(p):
            parts.append(pd.read_csv(p, parse_dates=["date"]))
    if not parts:
        return None
    st = pd.concat(parts, ignore_index=True)
    st["sy"] = _season_year(st["date"])
    return st.drop_duplicates(["league", "home", "away", "sy"], keep="last").drop(columns="sy").sort_values("date").reset_index(drop=True)


def find_team(query, team_league, matches):
    q = _norm(query)
    recent = set(matches[matches.date >= matches.date.max() - pd.Timedelta(days=500)].pipe(
        lambda d: list(d.home) + list(d.away)))
    names = [t for t in team_league if t in recent] or list(team_league)
    exact = [t for t in names if _norm(t) == q]
    if exact:
        return exact[0]
    cand = [t for t in names if q in _norm(t) or _norm(t) in q]
    if len(cand) == 1:
        return cand[0]
    sys.exit(f"Team '{query}': " + (f"ambiguous -> {cand}" if cand else "not found. Run:  football_model.py teams"))


def devig(odds):
    inv = np.array([1 / o for o in odds])
    return inv / inv.sum(), inv.sum() - 1


def _fit_models(g, kind):
    ref = np.datetime64((g.date.max() + pd.Timedelta(days=1)).date())
    dc = DixonColes(DEFAULT_HALFLIFE, DEFAULT_REG).fit(g, ref) if kind in ("goals", "blend") else None
    ol = (OrderedLogit(DEFAULT_HALFLIFE, DEFAULT_REG, alpha=DEFAULT_ALPHA, lineups=DEFAULT_LINEUPS).fit(g, ref)
          if kind in ("outcome", "blend") else None)
    return dc, ol


MODEL_LABEL = {"outcome": "results-only (win/draw/loss; xG as a soft training signal, lineup-aware)",
               "goals": "goals model (Dixon-Coles)",
               "blend": "50/50 blend of the results-only and goals models"}


def parse_absent(arg):
    """'Saka,Odegaard:0.5' -> (total weight, ['Saka(1)', 'Odegaard(0.5)']). Weight 1 = regular starter, 0.5 = rotation."""
    total, names = 0.0, []
    for tok in (arg or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        name, _, w = tok.partition(":")
        wt = float(w) if w.strip() else 1.0
        total += wt
        names.append(f"{name.strip()}({wt:g})")
    return total, names


def load_absences(path, matches, team_league):
    """CSV with columns team,player[,weight] -> {canonical team: summed weight}."""
    out = {}
    if not path:
        return out
    df = pd.read_csv(path)
    for _, r in df.iterrows():
        w = float(r["weight"]) if "weight" in df.columns and pd.notna(r["weight"]) else 1.0
        t = find_team(str(r["team"]), team_league, matches)
        out[t] = out.get(t, 0.0) + w
    return out


def _enrich_line(ol):
    parts = []
    if ol.n_xg:
        parts.append(f"xG signal on {ol.n_xg} of {ol.n_matches} training matches (weight {ol.alpha:g})")
    parts.append(f"lineup effect {ol.kappa:.3f} rating points per missing regular" if ol.kappa > 1e-6
                 else "no lineup data for this league (absences have no effect)")
    return "; ".join(parts)


def cmd_predict(a):
    """ALL matches: probabilities for any league match, no confidence filter."""
    matches, team_league = load_data(a.data, a.extra)
    home, away = find_team(a.home, team_league, matches), find_team(a.away, team_league, matches)
    lh, la = team_league[home], team_league[away]
    if lh != la or a.comp in CUPS:
        return _predict_cup(a, matches, home, away, a.comp if a.comp in CUPS else "UCL")
    g = matches[matches.league == lh]
    dc, ol = _fit_models(g, a.model)
    ref = ol or dc
    fa = load_absences(a.absences, matches, team_league)
    ah, nh = parse_absent(a.absent_home)
    aa, na = parse_absent(a.absent_away)
    ah, aa = ah + fa.get(home, 0.0), aa + fa.get(away, 0.0)
    print(f"\n{home} (home) vs {away} (away) - {LEAGUE_NAMES.get(lh, lh)}")
    print(f"Model: {MODEL_LABEL[a.model]}")
    print(f"Trained on {ref.n_matches} matches, latest result in data: {g.date.max().date()}")
    if ol:
        print("Inputs: " + _enrich_line(ol))
    age = (pd.Timestamp.today() - g.date.max()).days
    if age > 14:
        print(f"  ! data is {age} days old - run `update` (and `enrich` for the Premier League) or add --extra results.csv")
    for t in (home, away):
        if not ref.known(t) or ref.team_weight[ref.idx[t]] < 8:
            print(f"  ! few recent matches for {t} (promoted / new?) - treat its numbers as less reliable")
    ps, s = [], None
    if ol:
        ps.append(np.array(ol.probs(home, away, ah, aa)))
        if (ah or aa) and ol.kappa > 1e-6:
            base = np.array(ol.probs(home, away))
            print(f"Absences: {home} {ah:g} ({', '.join(nh) or '-'}) | {away} {aa:g} ({', '.join(na) or '-'})  ->  "
                  f"home win {base[0]*100:.1f}% -> {ps[0][0]*100:.1f}%")
    if dc:
        s = dc.summary(home, away)
        ps.append(np.array([s["home_win"], s["draw"], s["away_win"]]))
    p = np.mean(ps, axis=0)
    print("\n1X2            model    fair odds")
    for lab, pr in zip((f"{home} win", "Draw", f"{away} win"), p):
        print(f"  {lab[:22]:22s} {pr*100:5.1f}%   {1/pr:5.2f}")
    if a.odds:
        mk, margin = devig(a.odds)
        bl = a.blend * p + (1 - a.blend) * mk
        print(f"\nMarket odds {a.odds} -> margin {margin*100:.1f}% removed:")
        print("  market  H/D/A: " + " / ".join(f"{x*100:.1f}%" for x in mk))
        print(f"  blended H/D/A ({int(a.blend*100)}% model, {int((1-a.blend)*100)}% market): " +
              " / ".join(f"{x*100:.1f}%" for x in bl))
        print("  (the blend weight is a heuristic, not validated - no historical odds in this dataset)")
    if s:
        print(f"\nGoals model: expected goals {s['xg_home']:.2f} - {s['xg_away']:.2f}")
        print("Most likely scores: " + ", ".join(f"{i}-{j} ({pr*100:.1f}%)" for i, j, pr in s["top_scores"]))
        print(f"Over 1.5 / 2.5 / 3.5: {s['over_1.5']*100:.0f}% / {s['over_2.5']*100:.0f}% / {s['over_3.5']*100:.0f}%")
        print(f"Both teams score: {s['btts']*100:.0f}%")
    _print_counts(Engine(matches, load_stats(a.data)), lh, home, away)
    print()


def _print_counts(eng, lg, home, away):
    for stat, label, lines in (("corners", "Corners", CORNER_LINES), ("yellow", "Yellow cards", YELLOW_LINES)):
        cm = eng._count(lg, stat)
        if cm is None or not (cm.known(home) and cm.known(away)):
            print(f"\n{label}: no data for this competition (run `enrich` for corner/card data)")
            continue
        r = cm.predict(home, away, lines)
        print(f"\n{label}: expected {r['home']:.1f} - {r['away']:.1f} (total {r['total']:.1f}); "
              + ", ".join(f"over {k}: {v*100:.0f}%" for k, v in r["over"].items()))
    print("  (corner and card totals are only slightly more predictable than the league average - see `backtest`)")


def _predict_cup(a, matches, home, away, comp):
    """Clubs from different leagues (or --comp UCL/UEL/UECL): one pooled rating scale with a strength offset per league."""
    eng = Engine(matches, None)
    if not eng.known(comp, home, away):
        sys.exit("One of the teams has no recent matches in the pooled data.")
    o = eng.predict(comp, home, away)
    print(f"\n{home} (home) vs {away} (away) - {LEAGUE_NAMES[comp]} model (one rating scale for all clubs)")
    print("\n1X2            model    fair odds")
    for lab, pr in zip((f"{home} win", "Draw", f"{away} win"), o["p"]):
        print(f"  {lab[:22]:22s} {pr*100:5.1f}%   {1/pr:5.2f}")
    g = o["goals"]
    print(f"\nGoals (estimated from the win/draw/loss probabilities and the typical total in this competition): "
          f"{g['h']:.2f} - {g['a']:.2f}; over 2.5: {g['over_2.5']*100:.0f}%; both teams score: {g['btts']*100:.0f}%")
    print("Corners / cards: no data for cup matches.\n")


def cmd_picks(a):
    """ONLY high-confidence matches: scans upcoming fixtures and keeps those where one outcome >= threshold."""
    matches, team_league, fixtures = load_data(a.data, a.extra, with_fixtures=True)
    start = pd.Timestamp(a.start).normalize() if a.start else pd.Timestamp.today().normalize()
    end = start + pd.Timedelta(days=a.days)
    fx = _fixture_pool(matches, fixtures, start, end)
    fa = load_absences(a.absences, matches, team_league)
    print(f"\nFixtures {start.date()} .. {end.date()}: {len(fx)} not yet played in the data")
    if not len(fx):
        print("  (nothing to scan - widen --days, run `fetch`, or run `espn` for the cups and the Saudi league)\n")
        return
    eng = Engine(matches, None)
    pk = os.path.join(a.data, "backtest_v2.pkl")
    hist = pd.read_pickle(pk) if os.path.exists(pk) else None
    rows = []
    for lg, gf in fx.groupby("league"):
        if lg not in COMPS:
            continue
        last = eng.last_date(lg)
        if last is not None and (start - last).days > (40 if lg in CUPS else 14):
            print(f"  ! {LEAGUE_NAMES[lg]}: results in the data end {last.date()} ({(start - last).days} days ago) - run `update` / `espn` first")
        for r in gf.itertuples():
            if not eng.known(lg, r.home, r.away):
                continue
            o = eng.predict(lg, r.home, r.away, fa.get(r.home, 0.0), fa.get(r.away, 0.0))
            rows.append((o["conf"], r.date, lg, r.home, r.away, ["home win", "draw", "away win"][o["pick"]], o["p"]))
    rows.sort(key=lambda x: -x[0])

    def tested(lg):
        if hist is None:
            return False
        d = hist[hist.grp == GROUP_OF[lg]]
        row = precision_table(d, (a.threshold,))[0] if len(d) else None
        return bool(row and row[1] >= 30 and row[3] >= 0.75)

    keep = [x for x in rows if x[0] >= a.threshold and tested(x[2])]
    skipped = sum(1 for x in rows if x[0] >= a.threshold and not tested(x[2]))
    print(f"Scanned {len(rows)}; {len(keep)} reach the {a.threshold*100:.0f}% confidence bar in competitions with a backtest\n")
    for conf, d, lg, h, aw, pick, p in keep:
        grp = hist[hist.grp == GROUP_OF[lg]]
        row = precision_table(grp, (a.threshold,))[0]
        print(f"  {d.date()}  {LEAGUE_NAMES[lg]:18s} {h} v {aw}\n      pick: {pick}  {conf*100:.1f}%  (fair odds {1/conf:.2f})   "
              f"H/D/A {p[0]*100:.0f}/{p[1]*100:.0f}/{p[2]*100:.0f}   [group hit rate at this bar: {row[3]*100:.0f}%, n={row[1]}]")
    if skipped:
        print(f"\n  {skipped} more at >= {a.threshold*100:.0f}% were left out because their competition has no backtest yet (run `backtest`).")
    if not keep and rows:
        best = rows[0]
        print(f"  none. Most confident: {best[3]} v {best[4]} -> {best[5]} {best[0]*100:.1f}%")
    if hist is None:
        print("\nRun `backtest` once to see how often picks at this confidence were right historically.")
    print("This is a statistical estimate, not a guarantee; check the market price and team news before relying on a pick.\n")


def cmd_backtest(a):
    matches, _ = load_data(a.data)
    kw = {"alpha": DEFAULT_ALPHA, "lineups": DEFAULT_LINEUPS}
    print("Walk-forward test (every prediction uses only matches played before it):")
    df = run_all(matches, kw)
    df.to_pickle(os.path.join(a.data, "backtest_v2.pkl"))
    names = {"top5": "Top-5 leagues", "tier2": "Second divisions", "other": "Turkey / Portugal / Netherlands", "saudi": "Saudi Pro League", "cups": "UEFA cups"}
    print(f"\nUnseen matches: {len(df)}")
    for grp, d in df.groupby("grp"):
        m = metrics(d)
        b = d[["bh", "bd", "ba"]].copy()
        b.columns = ["ph", "pd", "pa"]
        b["hg"], b["ag"] = d.hg.values, d.ag.values
        mb = metrics(b)
        print(f"  {names.get(grp, grp):42s} n={m['n']:5d}  accuracy {m['acc']*100:.1f}%  log-loss {m['logloss']:.4f} (league base rates {mb['logloss']:.4f})")
    print("\nHit rate when the model is confident (top outcome probability >= threshold):")
    for grp, d in df.groupby("grp"):
        print(f"  {names.get(grp, grp)}")
        print("    threshold   matches   share of all   right    95% interval")
        for t, n, share, hit, lo, hi in precision_table(d):
            print(f"       {t*100:3.0f}%     {n:6d}      {share*100:5.1f}%      {hit*100:5.1f}%   {lo*100:4.0f}-{hi*100:.0f}%" if n else f"       {t*100:3.0f}%          0")
    print("\nCalibration (predicted vs actual frequency, all competitions):")
    for r in calibration(df):
        print(f"  {r[0]}  n={r[1]:5d}  predicted {r[2]:.3f}  actual {r[3]:.3f}")
    st = load_stats(a.data)
    if st is not None:
        print("\nCorners / yellow cards: error of the expected TOTAL vs simply using the league average (lower is better)")
        for lg in ("EPL", "LaLiga", "SerieA", "Bundesliga", "Ligue1"):
            _count_backtest(st, lg)


def _count_backtest(st, lg, since="2025-08-01"):
    g = st[st.league == lg]
    out = []
    for stat, (hc, ac) in (("corners", ("hc", "ac")), ("yellow", ("hy", "ay"))):
        test = g[g.date >= since].dropna(subset=[hc, ac])
        if test.empty:
            continue
        e1, e0 = [], []
        cuts = list(pd.date_range(test.date.min().normalize().replace(day=1), test.date.max() + pd.Timedelta(days=1), freq="2MS"))
        cuts.append(test.date.max() + pd.Timedelta(days=1))
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            w = test[(test.date >= lo) & (test.date < hi)]
            if w.empty:
                continue
            mod = CountModel().fit(g, hc, ac, np.datetime64(lo.date()))
            past = g[(g.date < lo) & (g.date >= lo - pd.Timedelta(days=730))].dropna(subset=[hc, ac])
            base = (past[hc] + past[ac]).mean()
            for r in w.itertuples():
                if mod.known(r.home) and mod.known(r.away):
                    l, n = mod.rates(r.home, r.away)
                    y = getattr(r, hc) + getattr(r, ac)
                    e1.append((y - l - n) ** 2)
                    e0.append((y - base) ** 2)
        if e1:
            out.append(f"{stat}: {np.sqrt(np.mean(e1)):.2f} vs {np.sqrt(np.mean(e0)):.2f} (n={len(e1)})")
    if out:
        print(f"  {LEAGUE_NAMES[lg]:16s} " + " | ".join(out))


def cmd_enrich(a):
    """Download xG + player-minutes data (Premier League) and build xg.csv / lineups.csv in the data folder."""
    matches, _ = load_data(a.data)
    print("Downloading xG and lineup data from GitHub (git, ~45 MB, one time)...")
    fetch_fpl(a.data)
    rep = build_enrichment(a.data, matches)
    print(f"Premier League matches in base data: {rep['epl_matches']}")
    print(f"  xG rows: {rep['xg_rows']} (Understat {rep['xg_understat']}, FPL {rep['xg_fpl']})  range {rep['xg_range']}")
    print(f"  lineup rows: {rep['lineup_rows']}  range {rep['lineup_range']}")
    if rep["unmatched_teams"]:
        print(f"  ! team names not matched: {rep['unmatched_teams']}")
    print("Saved xg.csv and lineups.csv - `predict` / `picks` / `backtest` use them automatically.")
    print("Other leagues: put your own rows in the same CSV layout into xg.csv / lineups.csv (see README in the script header).")
    _enrich_stats(a.data, matches)


def _enrich_stats(data_dir, matches):
    """Corner and yellow-card history (13 domestic leagues) from a public GitHub mirror of football-data.co.uk."""
    import io
    import urllib.request
    sp = os.path.join(data_dir, "stats.csv")
    if os.path.exists(sp) and time.time() - os.path.getmtime(sp) < 7 * 86400:
        print("\nCorner / card history is less than a week old - not downloading it again.")
        return
    print("\nDownloading corner / card history (one file, ~45 MB)...")
    try:
        req = urllib.request.Request(STATS_URL, headers={"User-Agent": "Mozilla/5.0"})
        raw = pd.read_csv(io.BytesIO(urllib.request.urlopen(req, timeout=120).read()), low_memory=False)
        st = build_stats_table(raw, matches, FD_ALIASES, clean_name)
        st.to_csv(os.path.join(data_dir, "stats.csv"), index=False)
        print(f"Saved stats.csv: {len(st)} matches with corners/cards, latest {pd.to_datetime(st.date).max().date()}")
    except Exception as e:
        print(f"  ! corner/card download failed ({type(e).__name__}: {e}); the page will show 'no data' for them.")


def cmd_teams(a):
    matches, team_league = load_data(a.data)
    recent = set(list(matches[matches.date >= matches.date.max() - pd.Timedelta(days=500)].home) +
                 list(matches[matches.date >= matches.date.max() - pd.Timedelta(days=500)].away))
    for lg in [k for k in LEAGUE_NAMES if k not in CUPS]:
        print(f"\n{LEAGUE_NAMES[lg]}:\n  " + ", ".join(sorted(t for t in recent if team_league.get(t) == lg)))


FD_CODES = {lg: div for div, lg in DIV_TO_LEAGUE.items()}   # football-data.co.uk file codes (E0, E1, SP1 ...)


def parse_fd_csv(text, league, known):
    """Parse a football-data.co.uk league CSV (Date, HomeTeam, AwayTeam, FTHG, FTAG) into our schema."""
    import difflib
    import io
    df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    names = {}

    def fix(n):
        if n not in names:
            c = clean_name(FD_ALIASES.get(n.strip(), n.strip()))
            if c not in known:
                close = difflib.get_close_matches(c, list(known), n=1, cutoff=0.8)
                c = close[0] if close else c
            names[n] = c
        return names[n]

    out = pd.DataFrame({
        "date": pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce"),
        "home": df["HomeTeam"].map(fix), "away": df["AwayTeam"].map(fix),
        "hg": df["FTHG"].astype(int), "ag": df["FTAG"].astype(int), "league": league,
    }).dropna(subset=["date"])
    unknown = sorted({n for n in set(out.home) | set(out.away) if n not in known})
    stats = None
    if {"HC", "AC", "HY", "AY"} <= set(df.columns):
        stats = pd.DataFrame({
            "date": out["date"], "home": out["home"], "away": out["away"],
            "hc": pd.to_numeric(df["HC"], errors="coerce").values, "ac": pd.to_numeric(df["AC"], errors="coerce").values,
            "hy": pd.to_numeric(df["HY"], errors="coerce").values, "ay": pd.to_numeric(df["AY"], errors="coerce").values,
            "league": league}).dropna(subset=["date"])
    return out, unknown, stats


def cmd_update(a):
    """Pull current-season results from football-data.co.uk into <data>/extra_results.csv."""
    import urllib.request
    matches, team_league = load_data(a.data)
    today = pd.Timestamp.today()
    y = today.year if today.month >= 7 else today.year - 1
    code = f"{y % 100:02d}{(y + 1) % 100:02d}"
    cache = os.path.join(a.data, "extra_results.csv")
    frames, sframes, ok = [], [], 0
    for lg, fd in FD_CODES.items():
        url = f"https://www.football-data.co.uk/mmz4281/{code}/{fd}.csv"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            text = urllib.request.urlopen(req, timeout=30).read().decode("latin-1")
            known = {t for t, l in team_league.items() if l == lg}
            df, unknown, st = parse_fd_csv(text, lg, known)
            frames.append(df)
            if st is not None:
                sframes.append(st)
            ok += 1
            print(f"  {LEAGUE_NAMES[lg]:15s} {len(df):4d} results, latest {df.date.max().date()}")
            if unknown:
                print(f"    ! unmatched team names (add to FD_ALIASES): {unknown}")
        except Exception as e:  # network / format problems must not crash the model
            print(f"  {LEAGUE_NAMES[lg]:15s} failed: {type(e).__name__}: {e}")
    if not ok:
        sys.exit("No source reachable. Check your connection, or append results manually with --extra results.csv")
    new = pd.concat(frames, ignore_index=True)
    if os.path.exists(cache):
        new = pd.concat([pd.read_csv(cache, parse_dates=["date"]), new], ignore_index=True)
    new["sy"] = _season_year(new["date"])
    new = new.drop_duplicates(["home", "away", "sy"], keep="last").drop(columns="sy").sort_values("date")
    new.to_csv(cache, index=False)
    print(f"Saved {len(new)} rows to {cache}. `predict` now uses them automatically.")
    if sframes:
        sp = os.path.join(a.data, "stats_extra.csv")
        s = pd.concat(sframes, ignore_index=True)
        if os.path.exists(sp):
            s = pd.concat([pd.read_csv(sp, parse_dates=["date"]), s], ignore_index=True)
        s = s.drop_duplicates(["league", "home", "away", "date"], keep="last").sort_values("date")
        s.to_csv(sp, index=False)
        print(f"Saved {len(s)} corner/card rows to {sp}.")


def cmd_espn(a):
    """Fixtures + recent results for every competition from ESPN's public feed (Saudi league and UEFA cups come only from here)."""
    matches, _ = load_data(a.data)
    print("Fetching fixtures and results from ESPN (first run also downloads Saudi league history, ~1 minute)...")
    report = cmd_espn_fetch(a.data, matches)
    for lg, status, info in report:
        print(f"  {LEAGUE_NAMES[lg]:20s} {status:7s} {info}")
    if all(s in ("FAILED", "skipped") for _, s, _ in report):
        print("\nNo competition could be downloaded. Check the connection (or that espn.com is reachable); nothing was changed.")
    else:
        print("Saved espn_results.csv / espn_fixtures.csv / espn_odds.csv - the other commands use them automatically.")


def cmd_injuries(a):
    """Premier League injuries/suspensions from the official FPL feed (used automatically by `site`)."""
    matches, _ = load_data(a.data)
    try:
        df = fetch_injuries(a.data, matches)
    except Exception as e:
        print(f"Could not download the injury list ({type(e).__name__}: {e}). The site keeps working without it.")
        return
    print(f"Saved {len(df)} injured / doubtful regulars to injuries_epl.csv.")
    for t, g in df.groupby("team"):
        print(f"  {t}: " + ", ".join(g.sort_values("weight", ascending=False).player.head(5)))


def main():
    ap = argparse.ArgumentParser(description="Win/draw/loss, goals, corner and card estimates for 14 leagues and the UEFA cups")
    ap.add_argument("--data", default="football_data", help="folder for downloaded match data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download / refresh the base match data (git)")
    sub.add_parser("update", help="pull the latest results from football-data.co.uk (run before predict)")
    sub.add_parser("teams", help="list team names")
    sub.add_parser("backtest", help="walk-forward test on unseen seasons (also saves the data `picks` quotes)")
    sub.add_parser("enrich", help="download xG + lineups (Premier League) and corner/card history (13 leagues)")
    sub.add_parser("injuries", help="Premier League injuries and suspensions (official FPL feed)")
    sub.add_parser("espn", help="fixtures + results for all competitions incl. the Saudi league and UEFA cups (ESPN feed)")
    w = sub.add_parser("site", help="write predictions.html (all matches + high-confidence tab) from the current data")
    w.add_argument("--days", type=int, default=14, help="look-ahead window in days (default 14)")
    w.add_argument("--threshold", type=float, default=0.70, help="high-confidence bar (default 0.70)")
    w.add_argument("--from", dest="start", help="start date YYYY-MM-DD (default today)")
    w.add_argument("--out", default="predictions.html", help="output file (default predictions.html)")
    w.add_argument("--absences", help="CSV team,player[,weight] of unavailable players")
    w.add_argument("--extra", help="CSV of newer results: date,home,away,hg,ag[,league]")
    k = sub.add_parser("picks", help="ONLY high-confidence upcoming matches (separate from `predict`)")
    k.add_argument("--threshold", type=float, default=0.70, help="minimum probability of the top outcome (default 0.70)")
    k.add_argument("--days", type=int, default=7, help="look-ahead window in days (default 7)")
    k.add_argument("--from", dest="start", help="start date YYYY-MM-DD (default today)")
    k.add_argument("--absences", help="CSV team,player[,weight] of unavailable players")
    k.add_argument("--extra", help="CSV of newer results: date,home,away,hg,ag[,league]")
    p = sub.add_parser("predict", help="predict a league match")
    p.add_argument("home")
    p.add_argument("away")
    p.add_argument("--odds", type=float, nargs=3, metavar=("H", "D", "A"), help="decimal bookmaker odds to blend with")
    p.add_argument("--blend", type=float, default=0.5, help="weight of the model in the market blend (default 0.5)")
    p.add_argument("--model", choices=["outcome", "goals", "blend"], default="outcome",
                   help="outcome = win/draw/loss only (default), goals = Dixon-Coles, blend = average of both")
    p.add_argument("--extra", help="CSV of newer results: date,home,away,hg,ag[,league]")
    p.add_argument("--comp", choices=["UCL", "UEL", "UECL"], help="treat the match as a European cup tie (needed for two clubs from the same league)")
    p.add_argument("--absent-home", help='unavailable home players, e.g. "Saka,Odegaard:0.5" (1 = regular starter, 0.5 = rotation)')
    p.add_argument("--absent-away", help="unavailable away players, same format")
    p.add_argument("--absences", help="CSV team,player[,weight] of unavailable players")
    a = ap.parse_args()
    if a.cmd == "fetch":
        if os.path.isdir(a.data):
            for d in os.listdir(a.data):
                if d.startswith("of_"):
                    subprocess.run(["git", "-C", os.path.join(a.data, d), "pull", "-q"], check=False)
        fetch(a.data)
        print("Data up to date.")
    else:
        {"predict": cmd_predict, "picks": cmd_picks, "backtest": cmd_backtest, "teams": cmd_teams,
         "update": cmd_update, "enrich": cmd_enrich, "site": cmd_site, "espn": cmd_espn, "injuries": cmd_injuries}[a.cmd](a)


if __name__ == "__main__":
    main()
