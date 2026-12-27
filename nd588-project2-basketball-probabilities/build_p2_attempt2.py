#!/usr/bin/env python3
"""Rebuild nd588 Project 2 deck for Attempt 2 reviewer fixes."""
import sys
sys.path.insert(0, "/workspace/msai_ada/projects")

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from lxml import etree

from build_nd588_decks import (
    NAVY, TEAL, DARK, MUTED, LIGHT_BG, WHITE, BORDER,
    delete_slide_by_index, replace_cover_text, clear_body_placeholder,
    add_kpi_strip, add_picture_fit, add_styled_table, add_bullets_box,
)

TMPL = "/workspace/msai_ada/starters/nd588/P5_Calculate_Basketball_Scoring_Probabilities/calculate-basketball-scoring-probabilities-template.pptx"
OUT = "/workspace/msai_ada/projects/nd588_p2/Calculate_Basketball_Scoring_Probabilities.pptx"
FIGS = "/workspace/msai_ada/projects/nd588_p2/figs"

CARD_BG = RGBColor(0xF8, 0xFA, 0xFC)
ACCENT = RGBColor(0x1F, 0x4E, 0x79)


def set_run(run, text, size, bold=False, color=DARK, name="Arial"):
    run.text = text
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_card(slide, left, top, width, height, fill=CARD_BG):
    rect = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill
    rect.line.color.rgb = BORDER
    rect.line.width = Pt(1)
    # tighten corner
    try:
        rect.adjustments[0] = 0.08
    except Exception:
        pass
    tf = rect.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.08)
    tf.margin_bottom = Inches(0.06)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    return rect


def add_para(tf, runs, size=15, space_before=0, space_after=2, first=False, align=None, line_spacing=1.05):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    p.line_spacing = line_spacing
    if align is not None:
        p.alignment = align
    for item in runs:
        text, kwargs = item if isinstance(item, tuple) else (item, {})
        r = p.add_run()
        set_run(
            r,
            text,
            kwargs.get("size", size),
            bold=kwargs.get("bold", False),
            color=kwargs.get("color", DARK),
        )
    return p


def build():
    prs = Presentation(TMPL)
    delete_slide_by_index(prs, 1)
    replace_cover_text(
        prs.slides[0],
        "Empirical, Conditional, Binomial & Bayesian Shot Analysis (Stephen Curry, 2022–23)",
        "Hemanth Reganti",
    )

    # ----- Slide 3: Overall Shooting Statistics (unchanged) -----
    sl = prs.slides[2]
    clear_body_placeholder(sl)
    add_kpi_strip(sl, [
        ("Total Shots (69 Games)", "1,434", "703 Makes · 731 Misses"),
        ("Overall FG%", "49.02%", "1,735 FG pts · E[Pts] = 1.210"),
        ("2-Point Shooting", "57.72%", "374/648 (45.2% vol) · E[Pts] = 1.154"),
        ("3-Point Shooting", "41.86%", "329/786 (54.8% vol) · E[Pts] = 1.256"),
    ])
    add_bullets_box(sl, 0.75, 3.35, 18.50, 1.65, [
        ("High-Volume 3-Point Efficiency:", "Over half of Curry's 2022–23 shots are 3-pointers (54.8%, avg 26.8 ft), and despite a lower raw FG% (41.86% vs. 57.72% on 2-pt), 3-pointers generate +0.102 more expected points per shot (1.256 vs. 1.154)."),
        ("Zero Missing Data:", "All 1,434 shots across 69 regular-season games have complete spatial coordinates, quarter, distance, and lead status."),
    ], font_size=17.5, space_after=6)
    add_picture_fit(sl, f"{FIGS}/p2_overall_stats.png", 0.75, 5.05, 18.50, 4.75)

    # ----- Slide 4: Probabilities (binomial fix) -----
    sl = prs.slides[3]
    clear_body_placeholder(sl)
    add_kpi_strip(sl, [
        ("P(Make) / P(Miss)", "49.02% / 50.98%", "703 makes · 731 misses of 1,434"),
        ("Exactly 3 makes in next 4 shots", "24.02%", "C(4, 3) × p³ × (1 − p)¹"),
        ("Exactly 4 threes in next 5 shots", "20.39%", "C(5, 4) × p⁴ × (1 − p)¹"),
        ("Binomial P(X≥5 of 10)", "59.88%", "P(X=5)=24.56% · P(X≥7)=15.63%"),
    ])

    # Left: required binomial setups
    c1 = add_card(sl, 0.75, 3.32, 9.15, 3.05)
    tf = c1.text_frame
    add_para(tf, [("Exactly 3 makes in the next 4 shots", {"bold": True, "color": NAVY, "size": 16})], first=True, space_after=3)
    add_para(tf, [
        ("n = 4,  k = 3,  success = a make,  ", {"size": 14.5}),
        ("p = 703/1434 ≈ 0.490237", {"size": 14.5, "bold": True}),
    ], space_after=2)
    add_para(tf, [
        ("P(X = 3) = C(4, 3) × p³ × (1 − p)¹", {"size": 16, "bold": True, "color": NAVY}),
    ], space_after=2)
    add_para(tf, [
        ("= 4 × (0.490237)³ × (0.509763)¹ = 0.2402 = 24.02%", {"size": 15, "bold": True}),
    ], space_after=3)
    add_para(tf, [
        ("“Exactly 3 of 4” is not “3 in a row.” ", {"size": 13.5, "bold": True}),
        ("There are C(4, 3) = 4 distinct orderings of 3 makes and 1 miss (MMMX, MMXM, MXMM, XMMM). Three makes in a row is one ordered sequence: p³ = 11.78%.", {"size": 13.5}),
    ], space_after=0)

    c2 = add_card(sl, 0.75, 6.50, 9.15, 3.22)
    tf = c2.text_frame
    add_para(tf, [("Exactly 4 three-pointers in the next 5 shots", {"bold": True, "color": NAVY, "size": 16})], first=True, space_after=3)
    add_para(tf, [
        ("Success = the shot is a three-pointer, not a make.", {"size": 14.5, "bold": True}),
    ], space_after=2)
    add_para(tf, [
        ("n = 5,  k = 4,  ", {"size": 14.5}),
        ("p = 786/1434 ≈ 0.548117", {"size": 14.5, "bold": True}),
        ("  (three-point share of all attempts)", {"size": 14}),
    ], space_after=2)
    add_para(tf, [
        ("P(X = 4) = C(5, 4) × p⁴ × (1 − p)¹", {"size": 16, "bold": True, "color": NAVY}),
    ], space_after=2)
    add_para(tf, [
        ("= 5 × (0.548117)⁴ × (0.451883)¹ = 0.2039 = 20.39%", {"size": 15, "bold": True}),
    ], space_after=3)
    add_para(tf, [
        ("Also on this slide: ", {"size": 13.5, "bold": True, "color": NAVY}),
        ("P(2-pt) = 45.19%, P(3-pt) = 54.81%, P(Leading) = 50.35%. Joint: 2-pt make 26.08% (374), 3-pt make 22.94% (329). Streaks at p = 0.4902: P(2 in a row) = 24.03%; P(3 in a row) = 11.78%.", {"size": 13.5}),
    ], space_after=0)

    # Right: keep praised binomial chart, assumptions note next to / under it
    add_picture_fit(sl, f"{FIGS}/p2_probabilities.png", 10.10, 3.32, 9.15, 3.15)

    note = add_card(sl, 10.10, 6.58, 9.15, 3.14, fill=RGBColor(0xF1, 0xF5, 0xF9))
    tf = note.text_frame
    add_para(tf, [("Binomial assumptions", {"bold": True, "color": NAVY, "size": 16})], first=True, space_after=4)
    add_para(tf, [
        ("A binomial model assumes a fixed number of trials n, two outcomes on each trial, independent trials, and a constant success probability p.", {"size": 14}),
    ], space_after=4)
    add_para(tf, [
        ("Here p is not truly constant: ", {"size": 14, "bold": True}),
        ("make rate is 54.71% when leading vs. 43.26% when trailing/tied, and 67.6% at the rim (0–5 ft) vs. 36.4% from deep (29+ ft). Defense, fatigue, and shot selection can also break independence.", {"size": 14}),
    ], space_after=4)
    add_para(tf, [
        ("The chart keeps the Binomial(n = 10, p = 0.490) distribution; darker bars mark X ≥ 5.", {"size": 13.5, "color": MUTED}),
    ], space_after=0)

    # ----- Slide 5: Conditional Probabilities - Future -----
    sl = prs.slides[4]
    clear_body_placeholder(sl)
    add_kpi_strip(sl, [
        ("P(Make | 2-pointer)", "57.72%", "374/648 two-point attempts"),
        ("P(Make | 3-pointer)", "41.86%", "329/786 three-point attempts"),
        ("P(Lead | 2-pointer)", "51.54%", "334/648 two-point attempts"),
        ("P(Lead | 3-pointer)", "49.36%", "388/786 three-point attempts"),
    ])

    left = add_card(sl, 0.75, 3.32, 8.55, 3.15)
    tf = left.text_frame
    add_para(tf, [("Lead given shot type", {"bold": True, "color": NAVY, "size": 16})], first=True, space_after=3)
    add_para(tf, [
        ("The condition is shot type, so it fixes the denominator: divide by attempts of that type, not by all 1,434 shots.", {"size": 13.5}),
    ], space_after=3)
    add_para(tf, [
        ("P(Team had the lead | shot is a 3-pointer) = 388/786 = 49.36%", {"size": 14, "bold": True, "color": NAVY}),
    ], space_after=2)
    add_para(tf, [
        ("P(Team had the lead | shot is a 2-pointer) = 334/648 = 51.54%", {"size": 14, "bold": True, "color": NAVY}),
    ], space_after=3)
    add_para(tf, [
        ("Computed with pandas.crosstab(shot_type, lead, normalize='index'). ", {"size": 13}),
        ("Leading is the same flag used for P(Leading) = 722/1434 = 50.35% and P(Make | Leading) = 395/722 = 54.71%.", {"size": 13}),
    ], space_after=0)

    add_styled_table(
        sl, 0.75, 6.60, 8.55, 3.05,
        ["Shot type", "Not leading", "Leading", "Attempts", "P(Lead | type)"],
        [
            ["2-pointer", "314", "334", "648", "334/648 = 51.54%"],
            ["3-pointer", "398", "388", "786", "388/786 = 49.36%"],
            ["All shots", "712", "722", "1,434", "722/1434 = 50.35%"],
        ],
        font_size=12.5,
    )

    add_picture_fit(sl, f"{FIGS}/p2_conditional_future.png", 9.55, 3.32, 9.70, 3.30)

    right = add_card(sl, 9.55, 6.72, 9.70, 2.93)
    tf = right.text_frame
    add_para(tf, [("Make given shot type and context", {"bold": True, "color": NAVY, "size": 15.5})], first=True, space_after=3)
    add_para(tf, [
        ("P(Make | 2-pointer) = 374/648 = 57.72%.  P(Make | 3-pointer) = 329/786 = 41.86%.", {"size": 13.5}),
    ], space_after=3)
    add_para(tf, [
        ("P(Make | Leading) = 54.71% vs. trailing/tied 43.26% (+11.45 pp). Near the rim (0–5 ft) the make rate is 67.6%, falling to 36.4% at 29+ ft.", {"size": 13.5}),
    ], space_after=3)
    add_para(tf, [
        ("Hot-hand check: P(Make_t | Make_t−1) = 47.57% vs. P(Make_t | Miss_t−1) = 50.73%, consistent with shot-to-shot independence.", {"size": 13.5}),
    ], space_after=0)

    # ----- Slide 6: Retrospective / Bayes -----
    sl = prs.slides[5]
    clear_body_placeholder(sl)
    add_kpi_strip(sl, [
        ("P(3-pt | Make)", "46.80%", "Down from 54.81% prior (Bayes)"),
        ("P(2-pt | Make)", "53.20%", "Up from 45.19% prior (374/703)"),
        ("P(3-pt | Miss)", "62.52%", "457 of 731 misses are 3-pointers"),
        ("P(Leading | Make)", "56.19%", "vs. P(Leading | Miss) = 44.73%"),
    ])
    add_bullets_box(sl, 0.75, 3.36, 6.55, 6.40, [
        ("Bayes' Theorem Derivation:", "P(3-pt | Make) = P(Make | 3-pt) × P(3-pt) / P(Make) = (0.4186 × 0.5481) / 0.4902 = 46.80% (verified empirically: 329 / 703)."),
        ("Reversing the Conditioning:", "Although 3-pointers are 54.8% of all attempts, a randomly observed MAKE is more likely to be a 2-pointer (53.2% vs. 46.8%) because 2-pt FG% is higher."),
        ("Miss Diagnostics:", "Conversely, observing a MISS raises the posterior probability of a 3-pointer to 62.52% (457 / 731)."),
        ("Lead Posterior (Bayes):", "P(Leading | Make) = P(Make | Leading) × P(Leading) / P(Make) = (54.71% × 50.35%) / 49.02% = 56.19% (empirically 395/703)."),
    ], font_size=16, space_after=8)
    add_picture_fit(sl, f"{FIGS}/p2_conditional_retrospective.png", 7.50, 3.40, 11.75, 6.20)

    prs.save(OUT)
    print("Saved", OUT, "slides", len(prs.slides))


if __name__ == "__main__":
    build()
