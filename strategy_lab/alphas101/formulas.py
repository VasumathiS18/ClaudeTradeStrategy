"""The 101 formulas, in the paper's order and with the paper's sign.

Choices the paper leaves open, or that a single index forces (see also ops.py):
  vwap        typical price (high+low+close)/3: Dhan has no index VWAP before intraday history starts
  adv{d}      mean VOLUME over d bars. The formulas compare adv with volume, so they need one unit
  cap         close (an index's market cap moves with its level); only Alpha#56
  k           price rescaled so the current close is 50. A few formulas compare a price move with a
              fixed number that suits a normal share price; on a 25,000-point index the number
              would vanish. Used in 18, 28, 46, 49, 51, 84
"""
import numpy as np
import pandas as pd

from strategy_lab.alphas101.ops import (
    correlation, covariance, decay_linear, delay, delta, emax, emin, lt, product, signedpower, stddev,
    ts_argmax, ts_argmin, ts_max, ts_mean, ts_min, ts_rank, ts_sum, where,
)

ALPHAS = tuple(range(1, 102))
INDUSTRY = frozenset({48, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 89, 90, 91, 93, 97, 100})
DELAY0 = frozenset({42, 48, 53, 54})      # the paper trades these at the same close
REF_PRICE = 50.0


class Alphas:
    """Alphas(bars, window).compute(n) -> raw value of Alpha#n on every bar."""

    def __init__(self, bars: pd.DataFrame, window: int = 252):
        self.w = window
        self.o, self.h, self.l, self.c = (bars[k].astype(float) for k in ("open", "high", "low", "close"))
        self._volume = bars["volume"].astype(float) if "volume" in bars else None
        self.used_volume = False
        self.vwap = (self.h + self.l + self.c) / 3
        self.ret = self.c.pct_change()
        self.k = REF_PRICE / self.c

    @property
    def v(self) -> pd.Series:
        self.used_volume = True
        if self._volume is None:
            raise KeyError("this formula needs volume")
        return self._volume

    def adv(self, d):
        return ts_mean(self.v, d)

    def rank(self, x):
        return x.rolling(self.w, min_periods=self.w // 2).rank(pct=True)

    def scale(self, x):
        return x / x.abs().rolling(self.w, min_periods=self.w // 2).sum()

    def neut(self, x):
        return x - x.rolling(self.w, min_periods=self.w // 2).mean()

    def compute(self, n: int) -> pd.Series:
        self.used_volume = False
        with np.errstate(all="ignore"):
            x = getattr(self, f"a{n}")()
        return x.astype(float).replace([np.inf, -np.inf], np.nan)

    def a1(s):
        x = s.c.where(~(s.ret < 0), stddev(s.ret, 20))
        return s.rank(ts_argmax(signedpower(x, 2.0), 5)) - 0.5

    def a2(s): return -correlation(s.rank(delta(np.log(s.v), 2)), s.rank((s.c - s.o) / s.o), 6)
    def a3(s): return -correlation(s.rank(s.o), s.rank(s.v), 10)
    def a4(s): return -ts_rank(s.rank(s.l), 9)
    def a5(s): return s.rank(s.o - ts_sum(s.vwap, 10) / 10) * (-s.rank(s.c - s.vwap).abs())
    def a6(s): return -correlation(s.o, s.v, 10)

    def a7(s):
        d = delta(s.c, 7)
        return where(lt(s.adv(20), s.v), -ts_rank(d.abs(), 60) * np.sign(d), -1.0)

    def a8(s):
        x = ts_sum(s.o, 5) * ts_sum(s.ret, 5)
        return -s.rank(x - delay(x, 10))

    def _trend_or_revert(s, d):
        x = delta(s.c, 1)
        return where(lt(0 * x, ts_min(x, d)), x, where(lt(ts_max(x, d), 0 * x), x, -x))

    def a9(s): return s._trend_or_revert(5)
    def a10(s): return s.rank(s._trend_or_revert(4))

    def a11(s):
        x = s.vwap - s.c
        return (s.rank(ts_max(x, 3)) + s.rank(ts_min(x, 3))) * s.rank(delta(s.v, 3))

    def a12(s): return np.sign(delta(s.v, 1)) * -delta(s.c, 1)
    def a13(s): return -s.rank(covariance(s.rank(s.c), s.rank(s.v), 5))
    def a14(s): return -s.rank(delta(s.ret, 3)) * correlation(s.o, s.v, 10)
    def a15(s): return -ts_sum(s.rank(correlation(s.rank(s.h), s.rank(s.v), 3)), 3)
    def a16(s): return -s.rank(covariance(s.rank(s.h), s.rank(s.v), 5))

    def a17(s):
        return (-s.rank(ts_rank(s.c, 10)) * s.rank(delta(delta(s.c, 1), 1))) * s.rank(ts_rank(s.v / s.adv(20), 5))

    def a18(s):
        x = (s.c - s.o) * s.k
        return -s.rank(stddev(x.abs(), 5) + x + correlation(s.c, s.o, 10))

    def a19(s):
        return -np.sign((s.c - delay(s.c, 7)) + delta(s.c, 7)) * (1 + s.rank(1 + ts_sum(s.ret, 250)))

    def a20(s):
        return -s.rank(s.o - delay(s.h, 1)) * s.rank(s.o - delay(s.c, 1)) * s.rank(s.o - delay(s.l, 1))

    def a21(s):
        m8, sd, m2 = ts_mean(s.c, 8), stddev(s.c, 8), ts_mean(s.c, 2)
        r = s.v / s.adv(20)
        last = where((r >= 1).astype(float).where(r.notna()), 1.0, -1.0)
        return where(lt(m8 + sd, m2), -1.0, where(lt(m2, m8 - sd), 1.0, last))

    def a22(s): return -(delta(correlation(s.h, s.v, 5), 5) * s.rank(stddev(s.c, 20)))
    def a23(s): return where(lt(ts_mean(s.h, 20), s.h), -delta(s.h, 2), 0.0)

    def a24(s):
        x = delta(ts_mean(s.c, 100), 100) / delay(s.c, 100)
        return where((x <= 0.05).astype(float).where(x.notna()), -(s.c - ts_min(s.c, 100)), -delta(s.c, 3))

    def a25(s): return s.rank(((-s.ret * s.adv(20)) * s.vwap) * (s.h - s.c))
    def a26(s): return -ts_max(correlation(ts_rank(s.v, 5), ts_rank(s.h, 5), 5), 3)

    def a27(s):
        x = s.rank(ts_sum(correlation(s.rank(s.v), s.rank(s.vwap), 6), 2) / 2.0)
        return where((x > 0.5).astype(float).where(x.notna()), -1.0, 1.0)

    def a28(s): return s.scale(correlation(s.adv(20), s.l, 5) + ((s.h + s.l) / 2 - s.c) * s.k)

    def a29(s):
        x = s.rank(s.rank(-s.rank(delta(s.c - 1, 5))))
        x = s.rank(s.rank(s.scale(np.log(ts_sum(ts_min(x, 2), 1)))))
        return ts_min(product(x, 1), 5) + ts_rank(delay(-s.ret, 6), 5)

    def a30(s):
        c = s.c
        x = (np.sign(c - delay(c, 1)) + np.sign(delay(c, 1) - delay(c, 2))) + np.sign(delay(c, 2) - delay(c, 3))
        return ((1.0 - s.rank(x)) * ts_sum(s.v, 5)) / ts_sum(s.v, 20)

    def a31(s):
        x = s.rank(s.rank(s.rank(decay_linear(-s.rank(s.rank(delta(s.c, 10))), 10))))
        return x + s.rank(-delta(s.c, 3)) + np.sign(s.scale(correlation(s.adv(20), s.l, 12)))

    def a32(s): return s.scale(ts_mean(s.c, 7) - s.c) + 20 * s.scale(correlation(s.vwap, delay(s.c, 5), 230))
    def a33(s): return s.rank(-(1 - s.o / s.c))
    def a34(s): return s.rank((1 - s.rank(stddev(s.ret, 2) / stddev(s.ret, 5))) + (1 - s.rank(delta(s.c, 1))))
    def a35(s): return ts_rank(s.v, 32) * (1 - ts_rank(s.c + s.h - s.l, 16)) * (1 - ts_rank(s.ret, 32))

    def a36(s):
        return (2.21 * s.rank(correlation(s.c - s.o, delay(s.v, 1), 15)) + 0.7 * s.rank(s.o - s.c)
                + 0.73 * s.rank(ts_rank(delay(-s.ret, 6), 5)) + s.rank(correlation(s.vwap, s.adv(20), 6).abs())
                + 0.6 * s.rank((ts_mean(s.c, 200) - s.o) * (s.c - s.o)))

    def a37(s): return s.rank(correlation(delay(s.o - s.c, 1), s.c, 200)) + s.rank(s.o - s.c)
    def a38(s): return -s.rank(ts_rank(s.c, 10)) * s.rank(s.c / s.o)

    def a39(s):
        x = delta(s.c, 7) * (1 - s.rank(decay_linear(s.v / s.adv(20), 9)))
        return -s.rank(x) * (1 + s.rank(ts_sum(s.ret, 250)))

    def a40(s): return -s.rank(stddev(s.h, 10)) * correlation(s.h, s.v, 10)
    def a41(s): return (s.h * s.l) ** 0.5 - s.vwap
    def a42(s): return s.rank(s.vwap - s.c) / s.rank(s.vwap + s.c)
    def a43(s): return ts_rank(s.v / s.adv(20), 20) * ts_rank(-delta(s.c, 7), 8)
    def a44(s): return -correlation(s.h, s.rank(s.v), 5)

    def a45(s):
        return -((s.rank(ts_mean(delay(s.c, 5), 20)) * correlation(s.c, s.v, 2))
                 * s.rank(correlation(ts_sum(s.c, 5), ts_sum(s.c, 20), 2)))

    def _slope_change(s):
        return ((delay(s.c, 20) - delay(s.c, 10)) / 10 - (delay(s.c, 10) - s.c) / 10) * s.k

    def a46(s):
        x = s._slope_change()
        return where(lt(0 * x + 0.25, x), -1.0, where(lt(x, 0 * x), 1.0, -delta(s.c, 1) * s.k))

    def a47(s):
        return (((s.rank(1 / s.c) * s.v) / s.adv(20)) * ((s.h * s.rank(s.h - s.c)) / ts_mean(s.h, 5))
                - s.rank(s.vwap - delay(s.vwap, 5)))

    def a48(s):
        d = delta(s.c, 1)
        x = correlation(d, delta(delay(s.c, 1), 1), 250) * d / s.c
        return s.neut(x) / ts_sum((d / delay(s.c, 1)) ** 2, 250)

    def a49(s):
        x = s._slope_change()
        return where(lt(x, 0 * x - 0.1), 1.0, -delta(s.c, 1) * s.k)

    def a50(s): return -ts_max(s.rank(correlation(s.rank(s.v), s.rank(s.vwap), 5)), 5)

    def a51(s):
        x = s._slope_change()
        return where(lt(x, 0 * x - 0.05), 1.0, -delta(s.c, 1) * s.k)

    def a52(s):
        m = ts_min(s.l, 5)
        return ((-m + delay(m, 5)) * s.rank((ts_sum(s.ret, 240) - ts_sum(s.ret, 20)) / 220)) * ts_rank(s.v, 5)

    def a53(s): return -delta(((s.c - s.l) - (s.h - s.c)) / (s.c - s.l), 9)
    def a54(s): return -((s.l - s.c) * s.o ** 5) / ((s.l - s.h) * s.c ** 5)

    def a55(s):
        x = (s.c - ts_min(s.l, 12)) / (ts_max(s.h, 12) - ts_min(s.l, 12))
        return -correlation(s.rank(x), s.rank(s.v), 6)

    def a56(s):
        return -(s.rank(ts_sum(s.ret, 10) / ts_sum(ts_sum(s.ret, 2), 3)) * s.rank(s.ret * s.c))

    def a57(s): return -((s.c - s.vwap) / decay_linear(s.rank(ts_argmax(s.c, 30)), 2))
    def a58(s): return -ts_rank(decay_linear(correlation(s.neut(s.vwap), s.v, 3.92795), 7.89291), 5.50322)

    def a59(s):
        x = s.vwap * 0.728317 + s.vwap * (1 - 0.728317)
        return -ts_rank(decay_linear(correlation(s.neut(x), s.v, 4.25197), 16.2289), 8.19648)

    def _range_volume(s): return (((s.c - s.l) - (s.h - s.c)) / (s.h - s.l)) * s.v

    def a60(s): return -(2 * s.scale(s.rank(s._range_volume())) - s.scale(s.rank(ts_argmax(s.c, 10))))
    def a61(s): return lt(s.rank(s.vwap - ts_min(s.vwap, 16.1219)), s.rank(correlation(s.vwap, s.adv(180), 17.9282)))

    def a62(s):
        inner = lt(s.rank(s.o) + s.rank(s.o), s.rank((s.h + s.l) / 2) + s.rank(s.h))
        return -lt(s.rank(correlation(s.vwap, ts_sum(s.adv(20), 22.4101), 9.91009)), s.rank(inner))

    def a63(s):
        a = s.rank(decay_linear(delta(s.neut(s.c), 2.25164), 8.22237))
        mix = s.vwap * 0.318108 + s.o * (1 - 0.318108)
        return -(a - s.rank(decay_linear(correlation(mix, ts_sum(s.adv(180), 37.2467), 13.557), 12.2883)))

    def a64(s):
        a = ts_sum(s.o * 0.178404 + s.l * (1 - 0.178404), 12.7054)
        b = delta((s.h + s.l) / 2 * 0.178404 + s.vwap * (1 - 0.178404), 3.69741)
        return -lt(s.rank(correlation(a, ts_sum(s.adv(120), 12.7054), 16.6208)), s.rank(b))

    def a65(s):
        a = s.o * 0.00817205 + s.vwap * (1 - 0.00817205)
        return -lt(s.rank(correlation(a, ts_sum(s.adv(60), 8.6911), 6.40374)), s.rank(s.o - ts_min(s.o, 13.635)))

    def a66(s):
        x = ((s.l * 0.96633 + s.l * (1 - 0.96633)) - s.vwap) / (s.o - (s.h + s.l) / 2)
        x = x.replace([np.inf, -np.inf], np.nan).ffill()
        return -(s.rank(decay_linear(delta(s.vwap, 3.51013), 7.23052)) + ts_rank(decay_linear(x, 11.4157), 6.72611))

    def a67(s):
        return -(s.rank(s.h - ts_min(s.h, 2.14593))
                 ** s.rank(correlation(s.neut(s.vwap), s.neut(s.adv(20)), 6.02936)))

    def a68(s):
        a = ts_rank(correlation(s.rank(s.h), s.rank(s.adv(15)), 8.91644), 13.9333)
        return -lt(a, s.rank(delta(s.c * 0.518371 + s.l * (1 - 0.518371), 1.06157)))

    def a69(s):
        a = s.rank(ts_max(delta(s.neut(s.vwap), 2.72412), 4.79344))
        mix = s.c * 0.490655 + s.vwap * (1 - 0.490655)
        return -(a ** ts_rank(correlation(mix, s.adv(20), 4.92416), 9.0615))

    def a70(s):
        return -(s.rank(delta(s.vwap, 1.29456)) ** ts_rank(correlation(s.neut(s.c), s.adv(50), 17.8256), 17.9171))

    def a71(s):
        a = correlation(ts_rank(s.c, 3.43976), ts_rank(s.adv(180), 12.0647), 18.0175)
        b = s.rank((s.l + s.o) - (s.vwap + s.vwap)) ** 2
        return emax(ts_rank(decay_linear(a, 4.20501), 15.6948), ts_rank(decay_linear(b, 16.4662), 4.4388))

    def a72(s):
        a = decay_linear(correlation((s.h + s.l) / 2, s.adv(40), 8.93345), 10.1519)
        b = decay_linear(correlation(ts_rank(s.vwap, 3.72469), ts_rank(s.v, 18.5188), 6.86671), 2.95011)
        return s.rank(a) / s.rank(b)

    def a73(s):
        mix = s.o * 0.147155 + s.l * (1 - 0.147155)
        b = ts_rank(decay_linear(-(delta(mix, 2.03608) / mix), 3.33829), 16.7411)
        return -emax(s.rank(decay_linear(delta(s.vwap, 4.72775), 2.91864)), b)

    def a74(s):
        a = s.rank(correlation(s.c, ts_sum(s.adv(30), 37.4843), 15.1365))
        mix = s.h * 0.0261661 + s.vwap * (1 - 0.0261661)
        return -lt(a, s.rank(correlation(s.rank(mix), s.rank(s.v), 11.4791)))

    def a75(s):
        return lt(s.rank(correlation(s.vwap, s.v, 4.24304)),
                  s.rank(correlation(s.rank(s.l), s.rank(s.adv(50)), 12.4413)))

    def a76(s):
        b = ts_rank(correlation(s.neut(s.l), s.adv(81), 8.14941), 19.569)
        return -emax(s.rank(decay_linear(delta(s.vwap, 1.24383), 11.8259)), ts_rank(decay_linear(b, 17.1543), 19.383))

    def a77(s):
        a = decay_linear(((s.h + s.l) / 2 + s.h) - (s.vwap + s.h), 20.0451)
        return emin(s.rank(a), s.rank(decay_linear(correlation((s.h + s.l) / 2, s.adv(40), 3.1614), 5.64125)))

    def a78(s):
        a = ts_sum(s.l * 0.352233 + s.vwap * (1 - 0.352233), 19.7428)
        return (s.rank(correlation(a, ts_sum(s.adv(40), 19.7428), 6.83313))
                ** s.rank(correlation(s.rank(s.vwap), s.rank(s.v), 5.77492)))

    def a79(s):
        a = delta(s.neut(s.c * 0.60733 + s.o * (1 - 0.60733)), 1.23438)
        return lt(s.rank(a), s.rank(correlation(ts_rank(s.vwap, 3.60973), ts_rank(s.adv(150), 9.18637), 14.6644)))

    def a80(s):
        a = np.sign(delta(s.neut(s.o * 0.868128 + s.h * (1 - 0.868128)), 4.04545))
        return -(s.rank(a) ** ts_rank(correlation(s.h, s.adv(10), 5.11456), 5.53756))

    def a81(s):
        a = s.rank(s.rank(correlation(s.vwap, ts_sum(s.adv(10), 49.6054), 8.47743)) ** 4)
        return -lt(s.rank(np.log(product(a, 14.9655))), s.rank(correlation(s.rank(s.vwap), s.rank(s.v), 5.07914)))

    def a82(s):
        mix = s.o * 0.634196 + s.o * (1 - 0.634196)
        b = ts_rank(decay_linear(correlation(s.neut(s.v), mix, 17.4842), 6.92131), 13.4283)
        return -emin(s.rank(decay_linear(delta(s.o, 1.46063), 14.8717)), b)

    def a83(s):
        x = (s.h - s.l) / ts_mean(s.c, 5)
        return (s.rank(delay(x, 2)) * s.rank(s.rank(s.v))) / (x / (s.vwap - s.c))

    def a84(s):
        return signedpower(ts_rank(s.vwap - ts_max(s.vwap, 15.3217), 20.7127), delta(s.c, 4.96796) * s.k)

    def a85(s):
        a = s.rank(correlation(s.h * 0.876703 + s.c * (1 - 0.876703), s.adv(30), 9.61331))
        return a ** s.rank(correlation(ts_rank((s.h + s.l) / 2, 3.70596), ts_rank(s.v, 10.1595), 7.11408))

    def a86(s):
        a = ts_rank(correlation(s.c, ts_sum(s.adv(20), 14.7444), 6.00049), 20.4195)
        return -lt(a, s.rank((s.o + s.c) - (s.vwap + s.o)))

    def a87(s):
        a = s.rank(decay_linear(delta(s.c * 0.369701 + s.vwap * (1 - 0.369701), 1.91233), 2.65461))
        return -emax(a, ts_rank(decay_linear(correlation(s.neut(s.adv(81)), s.c, 13.4132).abs(), 4.89768), 14.4535))

    def a88(s):
        a = s.rank(decay_linear((s.rank(s.o) + s.rank(s.l)) - (s.rank(s.h) + s.rank(s.c)), 8.06882))
        b = correlation(ts_rank(s.c, 8.44728), ts_rank(s.adv(60), 20.6966), 8.01266)
        return emin(a, ts_rank(decay_linear(b, 6.65053), 2.61957))

    def a89(s):
        a = ts_rank(decay_linear(correlation(s.l * 0.967285 + s.l * (1 - 0.967285), s.adv(10), 6.94279), 5.51607), 3.79744)
        return a - ts_rank(decay_linear(delta(s.neut(s.vwap), 3.48158), 10.1466), 15.3012)

    def a90(s):
        return -(s.rank(s.c - ts_max(s.c, 4.66719)) ** ts_rank(correlation(s.neut(s.adv(40)), s.l, 5.38375), 3.21856))

    def a91(s):
        a = decay_linear(decay_linear(correlation(s.neut(s.c), s.v, 9.74928), 16.398), 3.83219)
        return -(ts_rank(a, 4.8667) - s.rank(decay_linear(correlation(s.vwap, s.adv(30), 4.01303), 2.6809)))

    def a92(s):
        a = ts_rank(decay_linear(lt((s.h + s.l) / 2 + s.c, s.l + s.o), 14.7221), 18.8683)
        b = decay_linear(correlation(s.rank(s.l), s.rank(s.adv(30)), 7.58555), 6.94024)
        return emin(a, ts_rank(b, 6.80584))

    def a93(s):
        a = ts_rank(decay_linear(correlation(s.neut(s.vwap), s.adv(81), 17.4193), 19.848), 7.54455)
        return a / s.rank(decay_linear(delta(s.c * 0.524434 + s.vwap * (1 - 0.524434), 2.77377), 16.2664))

    def a94(s):
        b = ts_rank(correlation(ts_rank(s.vwap, 19.6462), ts_rank(s.adv(60), 4.02992), 18.0926), 2.70756)
        return -(s.rank(s.vwap - ts_min(s.vwap, 11.5783)) ** b)

    def a95(s):
        b = s.rank(correlation(ts_sum((s.h + s.l) / 2, 19.1351), ts_sum(s.adv(40), 19.1351), 12.8742)) ** 5
        return lt(s.rank(s.o - ts_min(s.o, 12.4105)), ts_rank(b, 11.7584))

    def a96(s):
        a = ts_rank(decay_linear(correlation(s.rank(s.vwap), s.rank(s.v), 3.83878), 4.16783), 8.38151)
        b = ts_argmax(correlation(ts_rank(s.c, 7.45404), ts_rank(s.adv(60), 4.13242), 3.65459), 12.6556)
        return -emax(a, ts_rank(decay_linear(b, 14.0365), 13.4143))

    def a97(s):
        a = s.rank(decay_linear(delta(s.neut(s.l * 0.721001 + s.vwap * (1 - 0.721001)), 3.3705), 20.4523))
        b = ts_rank(correlation(ts_rank(s.l, 7.87871), ts_rank(s.adv(60), 17.255), 4.97547), 18.5925)
        return -(a - ts_rank(decay_linear(b, 15.7152), 6.71659))

    def a98(s):
        a = s.rank(decay_linear(correlation(s.vwap, ts_sum(s.adv(5), 26.4719), 4.58418), 7.18088))
        b = ts_argmin(correlation(s.rank(s.o), s.rank(s.adv(15)), 20.8187), 8.62571)
        return a - s.rank(decay_linear(ts_rank(b, 6.95668), 8.07206))

    def a99(s):
        a = correlation(ts_sum((s.h + s.l) / 2, 19.8975), ts_sum(s.adv(60), 19.8975), 8.8136)
        return -lt(s.rank(a), s.rank(correlation(s.l, s.v, 6.28259)))

    def a100(s):
        a = 1.5 * s.scale(s.neut(s.neut(s.rank(s._range_volume()))))
        b = s.scale(s.neut(correlation(s.c, s.rank(s.adv(20)), 5) - s.rank(ts_argmin(s.c, 30))))
        return -((a - b) * (s.v / s.adv(20)))

    def a101(s): return (s.c - s.o) / ((s.h - s.l) + 0.001)
