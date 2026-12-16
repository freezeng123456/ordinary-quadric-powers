"""Original-problem & baseline audit for ordinary-quadric-powers."""
import importlib.util, inspect, json, math, os, sys, time
from fractions import Fraction as F
from pathlib import Path

for _k in ("OPENBLAS","OMP","MKL","VECLIB_MAXIMUM","NUMEXPR"):
  os.environ.setdefault(f"{_k}_NUM_THREADS" if _k!="VECLIB_MAXIMUM" else "VECLIB_MAXIMUM_THREADS", "1")
import numpy as np, sympy as sp

PAIRS, pc = ((3,3),(3,4),(4,4),(4,5),(5,5)), time.perf_counter

def _load(name, p):
  if not p.exists(): return None, f"missing:{p.name}"
  try:
    s = importlib.util.spec_from_file_location(name, str(p))
    m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m)
    return m, None
  except Exception as e: return None, f"{type(e).__name__}:{e}"

def _fr(v):
  if isinstance(v, F): return v
  if isinstance(v, (int, np.integer)): return F(int(v))
  if isinstance(v, sp.Rational): return F(int(v.p), int(v.q))
  return F(str(v)) if isinstance(v, str) else F(float(v)).limit_denominator(10**15)

def _exact(A, b, x):
  try:
    xs = (list(x) if isinstance(x,(sp.MatrixBase,list,tuple)) else np.asarray(x).ravel().tolist()) if x is not None else []
    return len(xs)==len(A[0]) and all(sum(A[i][j]*_fr(xs[j]) for j in range(len(xs)))==b[i] for i in range(len(A)))
  except Exception: return False

def _unpack(r):
  if r is None: return None, False
  if isinstance(r, tuple): return next((i for i in r if isinstance(i,(list,np.ndarray,sp.MatrixBase))),None), next((i for i in r if isinstance(i,bool)),None)
  if isinstance(r, (list,np.ndarray,sp.MatrixBase)): return r, None
  g = r.get if isinstance(r,dict) else (lambda k: getattr(r,k,None))
  return next((g(k) for k in ("solution","x_exact","x") if g(k) is not None),None), next((bool(g(k)) for k in ("certified","verified","ok") if g(k) is not None),None)

_b = lambda v: bool(v[0]) if isinstance(v,tuple) else (bool(v.get("verified",v.get("ok",False))) if isinstance(v,dict) else bool(v))

def _sp(A, b):
  q = lambda c: sp.Rational(c.numerator, c.denominator)
  return sp.Matrix([[q(c) for c in r] for r in A]), sp.Matrix([q(c) for c in b])

_rec = lambda av,cl,ex,dt,**kw: {"avail":bool(av),"claimed":bool(cl),"exact":bool(ex),"dt":round(dt,6),**kw}

def _s_v6(v6, A, b):
  t0, cls = pc(), getattr(v6, "HybridCertificateEngine", None)
  if not cls: return _rec(0,0,0,0.0)
  try: eng = cls(); fn = getattr(eng,"solve_simple",None) or eng.solve
  except Exception: return _rec(0,0,0,pc()-t0)
  L = math.lcm(*([c.denominator for r in A for c in r]+[c.denominator for c in b]))
  raw, used = None, False
  for Aa, ba in ((A,b), _sp(A,b), ([[int(c*L) for c in r] for r in A],[int(c*L) for c in b])):
    try: raw, used = fn(Aa, ba), True; break
    except Exception as e:
      if any(k in str(e).lower() for k in ("inconsist","no sol","singul","rank")): used = True; break
  if not used: return _rec(0,0,0,pc()-t0)
  sol, cert = _unpack(raw)
  vok, vfn = False, getattr(v6, "verify_exact_linear_system", None)
  if vfn and sol is not None:
    try: vok = _b(vfn(A, b, [_fr(v) for v in (list(sol) if isinstance(sol,(sp.MatrixBase,list,tuple)) else np.asarray(sol).ravel().tolist())]))
    except Exception: pass
  return _rec(1, (cert if cert is not None else (vok if vfn else sol is not None)) or vok, _exact(A,b,sol), pc()-t0)

def _s_v5(v5, Af, bf, A, b):
  t0, fn = pc(), getattr(v5, "blocked_rrqr_solve_v51", None)
  if not fn: return _rec(0,0,0,0.0)
  raw, used = None, False
  for args in ((Af,bf,np.array([0.0])), (lambda _:Af, lambda _:bf, np.array([0.1,0.2]))):
    try: raw, used = fn(*args), True; break
    except Exception: continue
  if not used: return _rec(0,0,0,pc()-t0)
  xv, ok = _unpack(raw)
  if xv is not None:
    xv = np.asarray(xv, float)
    if xv.ndim==2: xv = xv[:,0] if xv.shape[0]==Af.shape[1] else xv[0,:]
  res = float(np.max(np.abs(Af@xv.ravel()-bf))) if (xv is not None and xv.size==Af.shape[1] and np.all(np.isfinite(xv))) else None
  return _rec(1, ok if ok is not None else (res is not None and res<=1e-12), _exact(A,b,xv), pc()-t0, res=res)

def _s_sp(A, b):
  t0, (Asp, bsp) = pc(), _sp(A, b)
  for m in (0, 1):
    try:
      x = Asp.LUsolve(bsp) if m==0 else (lambda s,p: s.subs({k:0 for k in p}) if p else s)(*Asp.gauss_jordan_solve(bsp))
      ok = all(e==0 for e in (Asp*x-bsp))
      return _rec(1, ok, ok, pc()-t0)
    except Exception: continue
  return _rec(1,0,0,pc()-t0)

def _s_np(Af, bf, A, b):
  t0 = pc(); x, _, rk, _ = np.linalg.lstsq(Af, bf, rcond=None)
  res = float(np.max(np.abs(Af@x-bf)))
  return _rec(1, np.all(np.isfinite(x)) and res<=1e-12, _exact(A,b,x), pc()-t0, res=res, rank=int(rk))

def _basis(v6, d, m, kind):
  t0, f2m = pc(), math.comb(d+2*m-1, 2*m)
  fn = getattr(v6, "build_equivariant_basis", None)
  qfn = getattr(v6, "make_standard_hyperbolic_quadric" if kind=="hyp" else "make_sum_of_squares_quadric", None)
  if not fn: return {"ok":False,"full":f2m,"red":None,"ratio":None}
  Q = qfn(d) if qfn else None
  pm = {"n_vars":d,"d":d,"n":d,"m":m,"degree":2*m,"quadric":Q,"q":Q}
  kw = {p: pm[p.lower()] for p in inspect.signature(fn).parameters if p.lower() in pm}
  for c in (lambda: fn(**kw), lambda: fn(d,2*m,Q), lambda: fn(d,m,Q)):
    try:
      r = c(); g = r.get if isinstance(r,dict) else (lambda k: getattr(r,k,None))
      fd, rd = g("full_dim") or g("ambient_dim") or f2m, g("reduced_dim") or g("num_orbits")
      if rd is None: rd = len(r["basis"]) if isinstance(r,dict) and "basis" in r else (int(min(r.shape)) if isinstance(r,np.ndarray) else len(r))
      return {"ok":True,"full":int(fd),"red":int(rd),"ratio":round(fd/rd,4) if rd else None,"fb":bool(rd>=fd),"dt":round(pc()-t0,6)}
    except Exception: continue
  return {"ok":False,"full":f2m,"red":None,"ratio":None}

def _v5_cert(v5, m):
  t0, tgt = pc(), math.comb(m+2, m)
  ctor, ver = getattr(v5,"construct_q_t_certificate_3_m",None), getattr(v5,"verify_q_t_certificate",None)
  if not (ctor and ver): return {"d":3,"m":m,"target":tgt,"ok":False}
  t = sp.Symbol("t")
  try: c = ctor(m, t)
  except Exception: return {"d":3,"m":m,"target":tgt,"ok":False}
  try:
    xs, target, weights, lforms, pord = c
    res = ver(f"(3,{m})", xs, target, weights, lforms, pord, t, 2 * m)
    ok = bool(getattr(res, "verified", getattr(res, "passed", getattr(res, "exact_match", False))))
    return {"d":3,"m":m,"target":tgt,"ok":ok,"dt":round(pc()-t0,6)}
  except Exception as e:
    return {"d":3,"m":m,"target":tgt,"ok":False,"error":str(e)}
  return {"d":3,"m":m,"target":tgt,"ok":False}

def run_audit() -> dict:
  t0, here = pc(), Path(__file__).resolve().parent
  v6, e6 = _load("v6_frozen", here/"improved_algo.py")
  v5, e5 = _load("v5_legacy", here.parent/"v5_experiments"/"improved_algo.py")
  checks = []
  chk = lambda n,c,th,a,ok,d: checks.append({"name":n,"category":c,"threshold":th,"actual":a,"passed":bool(ok),"detail":d})
  for n, m, e in (("load_v6",v6,e6),("load_v5",v5,e5)): chk(n,"env","loads",bool(m),bool(m),"ok" if m else str(e))
  qtc = [k for k in (dir(v6) if v6 else []) if not k.startswith("_") and callable(getattr(v6,k,None)) and any(s in k.lower() for s in ("q_t_cert","qt_cert","border_rank","construct_cert"))]
  v5c = {f"(3,{m})": _v5_cert(v5, m) for m in (3,4)}
  orbits = {f"({d},{m})":{"target_rank":math.comb(d+m-1,m),"hyp":_basis(v6,d,m,"hyp"),"sos":_basis(v6,d,m,"sos"),"v6_qt_cert":bool(qtc)} for d,m in PAIRS}
  hok, rats = sum(v["hyp"]["ok"] for v in orbits.values()), [v["hyp"]["ratio"] for v in orbits.values() if v["hyp"]["ratio"]]
  for m in (3,4): ok = v5c[f"(3,{m})"]["ok"]; chk(f"orig_v5_qt_3_{m}","orig","verified",ok,ok,f"v5(3,{m})={ok}")
  chk("orig_v6_qt_cert_all_5","orig","Q[t] certs (3,3)..(5,5)",len(qtc),bool(qtc),"v6.1 has orbit reduction+solver only; no explicit Q[t] cert for (4,4)/(4,5)/(5,5)" if not qtc else str(qtc))
  chk("orig_v6_orbits_all_5","orig","5/5 hyp ratio>1",f"{hok}/5",hok==5 and len(rats)==5 and min(rats)>1.0,f"ratios={rats}")

  e13, e14 = F(1,10**13), F(1,10**14)
  fm = lambda g: [[x if isinstance(x,F) else F(x) for x in r] for r in g]
  mul = lambda A, x: [sum(A[i][j]*x[j] for j in range(len(x))) for i in range(len(A))]
  A1 = [[F(5+i) if i==j else F(((i+1)*(j+2))%7-3,3) for j in range(5)] for i in range(5)]
  A2, A3 = fm([[1000003,3,0],[0,997,5],[7,0,104729]]), fm([[1,1,0],[1,1+e13,0],[0,0,3]])
  suite = [("well_5x5",A1,mul(A1,[F((-1)**i*(i+1),i+2) for i in range(5)])),("bad_prime",A2,mul(A2,[F(17,1000003),F(-23,997),F(31,104729)])),("ill_1e13",A3,mul(A3,[F(3,7),F(-5,11),F(2,3)]))]
  traps = [("trap_1e14_dup",fm([[1,2,-1],[1,2,-1],[0,1,4]]),[F(5),5+e14,F(3)]),("trap_1e14_dep",fm([[2,-1,3],[1,4,-2],[4,7,-1]]),[F(1),F(2),5+e14])]
  M = ("v6_1","v5_1","sympy_lu","numpy_lstsq")
  sr, agg, tr, fp, v6t = [], {m:[0,0,0.0] for m in M}, [], {m:0 for m in M}, 0
  for is_t, cid, A, b in [(0,*x) for x in suite]+[(1,*x) for x in traps]:
    Af, bf = np.array([[float(x) for x in r] for r in A]), np.array([float(x) for x in b])
    rs = {"v6_1":_s_v6(v6,A,b),"v5_1":_s_v5(v5,Af,bf,A,b),"sympy_lu":_s_sp(A,b),"numpy_lstsq":_s_np(Af,bf,A,b)}
    if not is_t:
      sr.append({"id":cid,**rs})
      for k,r in rs.items(): agg[k][0]+=r["avail"]; agg[k][1]+=(r["avail"] and r["exact"]); agg[k][2]+=r["dt"]
    else:
      v6t += rs["v6_1"]["avail"]; tr.append({"id":cid,"truth":"inconsistent_over_Q",**rs})
      for k,r in rs.items(): fp[k] += (r["avail"] and r["claimed"])
  r6 = round(agg["v6_1"][1]/len(suite), 4)
  chk("cmp_v6_exact_rate","solver","==1.0",r6,agg["v6_1"][0]==len(suite) and r6>=1.0,str({k:v[1] for k,v in agg.items()}))
  chk("cmp_1e14_zero_fp","trap","==0 FP",fp["v6_1"] if v6t==len(traps) else "unavail",v6t==len(traps) and fp["v6_1"]==0,f"FP={fp}")

  # --- Per-case Q[t] certificate identity & missing-case audit ---
  qt_per_case = {}
  exact_rank_cert_count = 0
  t_sym = sp.Symbol("t")
  for d, m in PAIRS:
    key = f"({d},{m})"
    tgt = math.comb(d + m - 1, m)
    entry = {"d": d, "m": m, "target_border_rank": tgt, "v6_present": False, "v5_present": False, "identity_verified": False, "actual_n_terms": None, "distinct_forms": None, "rank_matches_target": False, "gap_reason": "missing_in_both_v5_and_v6"}
    if d == 3 and m in (3, 4) and v5 is not None and hasattr(v5, "construct_q_t_certificate_3_m"):
      try:
        xs, target_expr, weights, lforms, pord = v5.construct_q_t_certificate_3_m(m, t_sym)
        vres = v5.verify_q_t_certificate(key, xs, target_expr, weights, lforms, pord, t_sym, 2 * m)
        n_terms = int(getattr(vres, "n_terms", len(weights)))
        dist_f = len(set(sp.expand(lf) for lf in lforms))
        id_ok = bool(getattr(vres, "verified", False))
        rk_ok = bool(id_ok and n_terms == tgt)
        entry.update({
          "v5_present": True,
          "identity_verified": id_ok,
          "neg_cancelled": bool(getattr(vres, "neg_cancelled", False)),
          "t0_exact": bool(getattr(vres, "t0_exact", False)),
          "pole_order": int(getattr(vres, "pole_order", pord)),
          "min_residual_order": int(getattr(vres, "min_residual_order", 0)),
          "actual_n_terms": n_terms,
          "distinct_forms": dist_f,
          "rank_matches_target": rk_ok,
          "gap_reason": "ok" if rk_ok else f"v5_identity_ok_but_rank_exceeds_target({n_terms}>{tgt});v6_missing",
        })
        if rk_ok:
          exact_rank_cert_count += 1
      except Exception as exc:
        entry["gap_reason"] = f"v5_error:{exc}"
    qt_per_case[key] = entry

  chk("qt_cert_per_case_rank_audit", "orig_qt_cert", "5/5 exact-rank Q[t] certs", f"{exact_rank_cert_count}/5", exact_rank_cert_count == 5, "v5(3,3) uses 16>10 terms, v5(3,4) uses 25>15 terms; (4,4)/(4,5)/(5,5) missing in both v5 & v6; v6 has 0/5 Q[t] certs.")

  # --- Bad-prime misjudgment audit on v6.1 HybridCertificateEngine ---
  bad_prime_audit = {}
  bp_def_ok = False
  bp_cust_ok = False
  bp_rec_and_0fp = False
  if v6 is not None and hasattr(v6, "HybridCertificateEngine"):
    eng = v6.HybridCertificateEngine()
    dp = v6._generate_default_primes(5)
    P3 = dp[0] * dp[1] * dp[2]
    P2 = dp[0] * dp[1]

    A_bp3, b_bp3 = [[F(P3), F(0)], [F(0), F(1)]], [F(1), F(1)]
    r_bp3 = eng.solve_simple(A_bp3, b_bp3)
    sp_bp3 = _s_sp(A_bp3, b_bp3)
    bp_def_ok = bool(r_bp3.certified and _exact(A_bp3, b_bp3, r_bp3.solution))
    bad_prime_audit["default_3_bad_primes_consistent"] = {
      "truth": "consistent_full_rank_over_Q",
      "bad_primes_hit": dp[:3],
      "sympy_lu_exact": sp_bp3["exact"],
      "v6_status": r_bp3.status,
      "v6_certified": bool(r_bp3.certified),
      "v6_rank": int(r_bp3.rank),
      "misjudged": not bp_def_ok,
      "notes": r_bp3.notes,
    }

    A_cust, b_cust = [[F(7 * 11 * 13), F(0)], [F(0), F(1)]], [F(1), F(1)]
    r_cust = eng.solve_simple(A_cust, b_cust, primes=[7, 11, 13, 17, 19, 23])
    sp_cust = _s_sp(A_cust, b_cust)
    bp_cust_ok = bool(r_cust.certified and _exact(A_cust, b_cust, r_cust.solution))
    bad_prime_audit["custom_3_bad_primes_consistent"] = {
      "truth": "consistent_full_rank_over_Q",
      "primes_passed": [7, 11, 13, 17, 19, 23],
      "sympy_lu_exact": sp_cust["exact"],
      "v6_status": r_cust.status,
      "v6_certified": bool(r_cust.certified),
      "v6_rank": int(r_cust.rank),
      "misjudged": not bp_cust_ok,
      "notes": r_cust.notes,
    }

    A_bp2, b_bp2 = [[F(P2), F(0)], [F(0), F(1)]], [F(1), F(1)]
    r_bp2 = eng.solve_simple(A_bp2, b_bp2)
    bp2_ok = bool(r_bp2.certified and _exact(A_bp2, b_bp2, r_bp2.solution))
    bad_prime_audit["default_2_bad_primes_consistent"] = {
      "truth": "consistent_full_rank_over_Q",
      "bad_primes_hit": dp[:2],
      "v6_status": r_bp2.status,
      "v6_certified": bool(r_bp2.certified),
      "v6_exact": bp2_ok,
      "bad_primes_skipped": int(r_bp2.bad_primes_skipped),
    }

    A_inc3, b_inc3 = [[F(1), F(0)], [F(1), F(0)], [F(0), F(1)]], [F(1), F(1 + P3), F(2)]
    r_inc3 = eng.solve_simple(A_inc3, b_inc3)
    inc3_ok = bool(not r_inc3.certified and r_inc3.status == "INCONSISTENT")
    bad_prime_audit["default_3_bad_primes_inconsistent_no_fp"] = {
      "truth": "inconsistent_over_Q_but_consistent_mod_p1_p2_p3",
      "bad_primes_fooled_mod_p": dp[:3],
      "v6_status": r_inc3.status,
      "v6_certified": bool(r_inc3.certified),
      "false_positive": bool(r_inc3.certified),
      "notes": r_inc3.notes[-2:],
    }
    bp_rec_and_0fp = bool(bp2_ok and inc3_ok)

  chk("bad_prime_false_inconsistency_default", "bad_prime", "certified & exact on consistent det=p1*p2*p3", bad_prime_audit.get("default_3_bad_primes_consistent", {}).get("v6_status"), bp_def_ok, "Consistent full-rank system over Q misjudged as INCONSISTENT after 3 default bad primes.")
  chk("bad_prime_false_nfp_custom", "bad_prime", "certified & exact on consistent det=1001", bad_prime_audit.get("custom_3_bad_primes_consistent", {}).get("v6_status"), bp_cust_ok, "Consistent well-conditioned system (cond=1001) misjudged as NUMERICAL_FALSE_POSITIVE when 3 bad primes precede 3 good primes.")
  chk("bad_prime_2bad_recovery_and_0fp", "bad_prime", "recovers on 2 bad primes & 0 FP on mod-p1p2p3 trap", bp_rec_and_0fp, bp_rec_and_0fp, "Recovers on 2 bad default primes (CRT reset) and exact check prevents false positive on inconsistent-over-Q trap.")

  dt = round(pc()-t0, 6); chk("runtime","perf","<6.0s",dt,dt<6.0,f"{dt:.4f}s")
  pn = sum(c["passed"] for c in checks)
  return {"repo":"ordinary-quadric-powers","original_problem_alignment":{"title":"Symmetric border rank of ordinary powers of quadrics","formula":"R_sym(Q^m)=binom(d+m-1,m)","v6_qt_certs":qtc,"v5_qt_certs":v5c,"qt_cert_per_case":qt_per_case,"orbits":orbits},"comparisons":{"solver_suite":{"summary":{k:{"exact_rate":round(v[1]/len(suite),4),"elapsed_s":round(v[2],6)} for k,v in agg.items()},"cases":sr},"trap_1e14":{"false_positives":fp,"cases":tr},"bad_prime_misjudgment":bad_prime_audit},"checks":checks,"summary":{"passed":pn,"total":len(checks),"failed":[c["name"] for c in checks if not c["passed"]],"elapsed_s":dt},"elapsed_s":dt}

if __name__ == "__main__":
  print(json.dumps(run_audit(), indent=2, ensure_ascii=False, default=str))
