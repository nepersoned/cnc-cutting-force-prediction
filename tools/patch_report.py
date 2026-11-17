p = "tools/make_report.py"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert a in s, a[:60]; s = s.replace(a, b)
rep("""(정상은 {f('[변환] I', 'exp08 제외')} N). <b>주파수 특징</b>은 효과 없음.\"""",
    """(정상은 {f('[변환] I', 'exp08 제외')} N). <b>주파수 특징</b>은 기본 변수에는 정상 조건을 개선({f('[주파수] + 주파수', 'exp08 제외')} N)하나 D에 더하면 오히려 악화({f('[주파수] D + 주파수', 'exp08 제외')} N).\"""")
rep("""f"기준 Ridge 대비 전체 {float(f('Ridge')) - float(f(H2n)):.0f} N, 정상 {float(f('Ridge', 'exp08 제외')) - float(f(H2n, 'exp08 제외')):.0f} N 감소."),""",
    """f"기준 Ridge 대비 오차 전체 {(1 - float(f(H2n)) / float(f('Ridge'))) * 100:.0f}%, 정상 {(1 - float(f(H2n, 'exp08 제외')) / float(f('Ridge', 'exp08 제외'))) * 100:.0f}% 감소, "
        f"정상 조건에서도 D 계열 단독(H1 {f(H1n, 'exp08 제외')} N)보다 좋음. 정상 조건 오차는 평균 힘(276 N)의 약 5%."),""")
open(p, "w", encoding="utf-8").write(s); print("report patched")
