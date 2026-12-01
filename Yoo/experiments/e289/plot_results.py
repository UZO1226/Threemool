"""Render the three studies on the previously verified development trade-off scale."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e286"))
from plot_cycle import plot

ROWS = (
    ("e287_daily_profile_costs","soft_actor","기존 Actor 특징 분류"),
    ("e287_daily_profile_costs","neutral_short","중립 방문 · 짧은 비용"),
    ("e287_daily_profile_costs","neutral_day","중립 방문 · 하루 비용"),
    ("e287_daily_profile_costs","visited_short","e286 방문 · 짧은 비용"),
    ("e287_daily_profile_costs","visited_day","e286 방문 · 하루 비용"),
    ("e288_profile_allocation","soft_raw","기존 센서 분류"),
    ("e288_profile_allocation","clock","횟수 고정 · 시간표"),
    ("e288_profile_allocation","greedy","횟수 고정 · 현재 점수"),
    ("e288_profile_allocation","opportunity","횟수 고정 · 미래 점수"),
    ("e289_profile_response","classification","같은 센서 · 분류"),
    ("e289_profile_response","pooled","물리량 · 통합 회귀"),
    ("e289_profile_response","average","물리량 · 양쪽 평균"),
    ("e289_profile_response","agreement","물리량 · 양쪽 합의"),
)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    plot(args.root,args.output,ROWS)
