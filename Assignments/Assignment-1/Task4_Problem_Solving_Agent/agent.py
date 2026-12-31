"""Hospital delivery agent: model-based, utility-based, A* planning. Standard library only.
All map values are illustrative assumptions, not data from a real hospital."""
import heapq, math

POS = {"Pharmacy":(0,0),"J1":(20,0),"J2":(40,0),"J3":(20,15),"J4":(40,15),
       "LiftA":(60,0),"LiftB":(60,30),"UpA":(60,0),"UpB":(60,30),
       "Ward":(80,10),"ICU":(80,30),"Lab":(40,30)}
# corridor: (length_m, speed_m_per_s, risk 0..1)
EDGES = {("Pharmacy","J1"):(20,1.0,0.1),("J1","J2"):(20,0.6,0.6),("J2","LiftA"):(20,1.0,0.2),
         ("J1","J3"):(15,1.0,0.1),("J3","J4"):(20,1.0,0.1),("J4","J2"):(15,1.0,0.1),
         ("J4","Lab"):(15,1.0,0.1),("J4","LiftB"):(25,1.0,0.1),
         ("UpA","Ward"):(23,0.8,0.3),("UpB","Ward"):(29,0.8,0.2),("UpB","ICU"):(20,0.6,0.4)}
LIFTS = {"A":("LiftA","UpA"),"B":("LiftB","UpB")}
RIDE, WAIT_UP, WAIT_DOWN, VMAX = 20, 15, 180, 1.0   # seconds, seconds, seconds, m/s
WEIGHTS = {"routine":(30.0,0.2), "urgent":(5.0,0.0)}  # (risk weight, energy weight)

def key(a,b): return frozenset((a,b))

class World:
    """The real environment. The agent only learns about it through percepts."""
    def __init__(self, blocked=(), lifts_down=()):
        self.blocked = {key(*e) for e in blocked}
        self.lifts_down = set(lifts_down)

class Belief:
    """Internal state: what the agent currently thinks is true."""
    def __init__(self):
        self.blocked = set()
        self.p_up = {"A":0.9,"B":0.9}

def neighbours(n, belief, urgent):
    for (a,b),(d,v,r) in EDGES.items():
        if n in (a,b) and key(a,b) not in belief.blocked:
            m = b if n==a else a
            yield m, d/v, r, d*0.1, None
    for name,(lo,hi) in LIFTS.items():
        if n in (lo,hi):
            m = hi if n==lo else lo
            p = belief.p_up[name]
            if p > 0:
                t = RIDE + p*WAIT_UP + (1-p)*WAIT_DOWN   # expected time
                yield m, t, 0.2, 1.0, name

def heuristic(n, goal):
    return math.dist(POS[n], POS[goal]) / VMAX       # never overestimates cost

def astar(start, goal, belief, mode="routine", time_only=False):
    wr, we = (0,0) if time_only else WEIGHTS[mode]
    frontier = [(heuristic(start,goal), 0.0, start, [start])]
    best = {start:0.0}
    while frontier:
        _, g, n, path = heapq.heappop(frontier)
        if n == goal: return path, g
        if g > best[n]: continue
        for m,t,r,e,_lift in neighbours(n, belief, mode=="urgent"):
            ng = g + t + wr*r + we*e
            if ng < best.get(m, float("inf")):
                best[m] = ng
                heapq.heappush(frontier,(ng+heuristic(m,goal), ng, m, path+[m]))
    return None, float("inf")

def lift_of(a,b):
    for name,pair in LIFTS.items():
        if {a,b} == set(pair): return name

def run(start, goal, world, mode="routine", deadline=200, kind="utility", log=None):
    """Simulate one delivery. kind: 'utility', 'shortest' (goal-based) or 'reflex'."""
    belief, pos, t, energy, risk = Belief(), start, 0.0, 0.0, 0.0
    trail, replans, plan = [start], 0, None
    say = log.append if log is not None else (lambda s: None)
    for step in range(30):
        if pos == goal: break
        if kind == "reflex": belief = Belief()      # a reflex agent keeps no memory
        # percept: corridors touching the current node
        for (a,b) in EDGES:
            if pos in (a,b) and key(a,b) in world.blocked and key(a,b) not in belief.blocked:
                belief.blocked.add(key(a,b))
                say(f"t={t:.0f}s at {pos}: senses corridor {a}-{b} is blocked")
                plan = None
        if kind == "reflex":
            opts = list(neighbours(pos, belief, False))
            # reacts only to what it sees now: greedy step toward the goal, no memory of visits
            nxt = min(opts, key=lambda o: math.dist(POS[o[0]],POS[goal]))[0]
        else:
            if plan is None or len(plan) < 2:
                plan, c = astar(pos, goal, belief, mode, time_only=(kind=="shortest"))
                if plan is None:
                    say("No safe route: stop and call staff"); break
                replans += 1
                eta, at = t, plan[0]
                for n in plan[1:]:
                    L = lift_of(at,n)
                    eta += RIDE+WAIT_UP if L else next(d/v for (a,b),(d,v,r) in EDGES.items() if {a,b}=={at,n})
                    at = n
                if eta > deadline: say(f"WARNING: predicted arrival {eta:.0f}s misses the {deadline}s deadline, alert staff")
                say(f"t={t:.0f}s at {pos}: plan {' > '.join(plan)} (cost {c:.1f})")
            nxt = plan[1]
        lift = lift_of(pos,nxt)
        if lift:
            if lift in world.lifts_down:
                t += 30; belief.p_up[lift] = 0.0; plan = None
                say(f"t={t:.0f}s: Lift {lift} did not arrive after 30s, marked unavailable")
                continue
            dt, r, e = RIDE+WAIT_UP, 0.2, 1.0
        else:
            d,v,r = EDGES.get((pos,nxt)) or EDGES[(nxt,pos)]
            dt, e = d/v, d*0.1
        t += dt; energy += e; risk += r
        pos = nxt; trail.append(pos)
        if plan: plan = plan[1:]
    ok = pos == goal
    late = max(0, t-deadline)
    score = (100 if ok and not late else 40 if ok else 0) - 10*risk - 0.5*energy - 0.5*late
    return {"score":round(score,1), "delivered":ok, "on_time":ok and t<=deadline, "time":round(t), "deadline":deadline,
            "risk":round(risk,1), "energy":round(energy,1), "replans":max(replans-1,0), "path":trail}
