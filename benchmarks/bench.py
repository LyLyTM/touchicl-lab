"""Eight exact tables for touchicl-lab. Run: python3 -m benchmarks.bench"""

from fractions import Fraction as F

from touchicl.core import (attention_mass, boundaries_fixed,
                           boundaries_phases, budget_census, execution,
                           library_average, library_novelty_average,
                           trace_policy)


def pct(p):
    return f"{float(p) * 100:.2f}%"


def table1():
    print("== 1. CCC trace compression, T=12: tokens / reconstruction error ==")
    for stay in [F(1, 2), F(3, 4), F(9, 10)]:
        for noise in [F(0), F(1, 20), F(1, 10), F(1, 5)]:
            row = []
            for pol in ["full", "ccc", "median", "stride2"]:
                tok, err = trace_policy(12, stay, noise, pol)
                row.append(f"{pol}:{float(tok):.2f}tok/{float(err):.3f}err")
            print(f"stay={float(stay):.2f} noise={float(noise):.2f} "
                  + " ".join(row))


def table2():
    print("\n== 2. Budget-capped CCC census, T=9, no noise ==")
    for stay in [F(1, 2), F(3, 4), F(9, 10)]:
        for B in [2, 3, 4]:
            t = budget_census(9, stay, B)
            print(f"stay={float(stay):.2f} B={B} segments="
                  f"{float(t['segments']):.2f} P(fits)={pct(t['fits'])} "
                  f"err first={float(t['first']):.3f} "
                  f"longest={float(t['longest']):.3f} "
                  f"optimal={float(t['optimal']):.3f} "
                  f"stride={float(t['stride']):.3f}")


def table3():
    print("\n== 3. Attention dilution: P(key token attended) ==")
    for k, m in [(4, 116), (4, 28), (8, 112)]:
        for w in [F(1, 10), F(1, 4), F(1)]:
            print(f"k={k} m={m} w={float(w):.2f} full="
                  f"{pct(attention_mass(k, m, w))} cut distractors 4x="
                  f"{pct(attention_mass(k, m // 4, w))} cut 16x="
                  f"{pct(attention_mass(k, max(m // 16, 1), w))}")


def table4():
    print("\n== 4. Execution T=16, anomaly q=5%/step, tolerance L=2, "
          "recovery r=90% ==")
    qs = [F(1, 20)] * 16
    for s, f in [(F(0), F(0)), (F(1, 2), F(1, 50)), (F(9, 10), F(1, 50)),
                 (F(9, 10), F(1, 10)), (F(1), F(1, 5))]:
        row = []
        for h in [1, 2, 4, 8, 16]:
            sc, cc = execution(qs, boundaries_fixed(16, h), s, f,
                               F(9, 10), 2)
            row.append(f"h={h}:{pct(sc)}/{float(cc):.2f}calls")
        print(f"monitor s={float(s):.2f} f={float(f):.2f} " + " ".join(row))


def table5():
    print("\n== 5. Two-phase granularity: 8 free steps q=1% + 8 contact "
          "steps q=10% ==")
    qs = [F(1, 100)] * 8 + [F(1, 10)] * 8
    for s, f in [(F(0), F(0)), (F(1, 2), F(1, 50))]:
        print(f"-- monitor s={float(s):.2f} f={float(f):.2f}")
        for h in [1, 2, 4, 8]:
            sc, cc = execution(qs, boundaries_fixed(16, h), s, f,
                               F(9, 10), 2)
            print(f"  fixed h={h}: {pct(sc)} {float(cc):.2f} calls")
        for hf, hc in [(8, 1), (8, 2), (4, 1), (8, 4)]:
            sc, cc = execution(qs, boundaries_phases([(8, hf), (8, hc)]),
                               s, f, F(9, 10), 2)
            print(f"  adaptive free h={hf} contact h={hc}: {pct(sc)} "
                  f"{float(cc):.2f} calls")


def table6():
    print("\n== 6. Monitor census: h=8 + monitor s=90% vs best-success "
          "fixed h=2 no monitor ==")
    print("cell = success gap (points) / call ratio, q rows x f columns")
    for qi in [1, 2, 5, 10]:
        q = F(qi, 100)
        base_sc, base_cc = execution([q] * 16, boundaries_fixed(16, 2),
                                     F(0), F(0), F(9, 10), 2)
        row = []
        for fi in [0, 1, 2, 5, 10]:
            sc, cc = execution([q] * 16, boundaries_fixed(16, 8),
                               F(9, 10), F(fi, 100), F(9, 10), 2)
            row.append(f"f={fi}%:{float(sc - base_sc) * 100:+.2f}pp/"
                       f"{float(cc / base_cc):.2f}x")
        print(f"q={qi}% (h=2 base {pct(base_sc)}/{float(base_cc):.2f} "
              f"calls) " + " ".join(row))


def table7():
    print("\n== 7. Self-evolving skill library, N=20 episodes, "
          "r_lib=95% r_probe=50% r_poison=10% ==")
    for M in [2, 4, 8, 16, 64]:
        row = []
        for eps in [F(0), F(1, 10), F(1, 4), F(1, 2)]:
            v = library_average(M, 20, F(19, 20), F(1, 2), F(1, 10), eps)
            row.append(f"eps={float(eps):.2f}:{pct(v)}")
        print(f"M={M} types " + " ".join(row) + "  (no library: 50.00%)")


def table8():
    print("\n== 8. Library vs novelty rate and horizon, M=8 types ==")
    for nu in [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]:
        row = []
        for N in [5, 20, 50]:
            v = library_novelty_average(8, N, nu, F(19, 20), F(1, 2))
            row.append(f"N={N}:{pct(v)}")
        print(f"novelty={float(nu):.2f} " + " ".join(row))


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table4()
    table5()
    table6()
    table7()
    table8()
