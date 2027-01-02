"""Nebulae, star clusters, galaxy clusters and the largest things there are, with their true sizes, and the ideas made with them.
Photos: ESA/Hubble and ESO (CC BY 4.0). Scale of the photos: their field of view x the distance, so every cloud is as large as it really is."""
from cosmos import data as D
from cosmos import deep as DP
from cosmos import ray as R
from cosmos import things as TH

LY = 9.4607e12
CREDIT = {"hourglass": "R. Sahai, J. Trauger (JPL), WFPC2 team, NASA/ESA", "catseye": "ESA/Hubble & NASA, Z. Tsvetanov", "ring": "NASA, ESA, C. R. O'Dell (Vanderbilt Univ.)", "butterfly": "NASA, ESA, Hubble SM4 ERO Team", "helix": "ESO",
          "crabneb": "NASA, ESA, A. Loll, J. Hester (Arizona State Univ.), D. De Martin", "bubble": "NASA, ESA, Hubble Heritage Team", "horsehead": "NASA, ESA, Hubble Heritage Team (AURA/STScI)", "pillars": "NASA, ESA/Hubble, Hubble Heritage Team",
          "casa": "NASA, ESA, Hubble Heritage, R. Fesen, J. Long", "orionneb": "ESO/G. Beccari", "eagle": "ESO", "lagoon": "ESO/VPHAS+ team", "omega": "ESO", "carina": "ESO, VPHAS+ Consortium/Cambridge Astronomical Survey Unit",
          "tarantula": "NASA, ESA, ESO, D. Lennon, E. Sabbi and team", "omegacen": "ESO", "tuc47": "ESO", "xmastree": "ESO", "gm51": "NASA, ESA, S. Beckwith (STScI), Hubble Heritage Team", "gm101": "ESA & NASA, K.D. Kuntz and team",
          "gm104": "NASA/ESA, Hubble Heritage Team", "gngc1300": "NASA, ESA, Hubble Heritage Team", "antennae": "NASA, ESA, Hubble Heritage, B. Whitmore", "tadpole": "NASA, H. Ford (JHU), ACS Science Team, ESA", "ghoag": "NASA/ESA, Hubble Heritage Team",
          "gm81": "NASA, ESA, Hubble Heritage Team, A. Zezas, J. Huchra", "gm82": "NASA, ESA, Hubble Heritage Team, J. Gallagher, M. Mountain, P. Puxley", "gm33": "ESO", "gcena": "ESO/WFI, MPIfR/ESO/APEX, NASA/CXC/CfA", "gngc1275": "NASA, ESA, A. Fabian (Univ. of Cambridge)"}
# key: name, tag, light-years across, distance in light-years, photo, span = half photo / half object, full = the cloud goes on outside of the photo
NEB = [("hourglass", "Hourglass Nebula", "Dying star", .58, 8000, "hourglass", 1.39, 0), ("catseye", "Cat's Eye Nebula", "Dying star", .4, 3300, "catseye", 1.33, 0), ("ring", "Ring Nebula", "Dying star", 1.0, 2570, "ring", 1.28, 0),
       ("butterfly", "Butterfly Nebula", "Dying star", 2.5, 3400, "butterfly", 1.02, 0), ("horsehead", "Horsehead Nebula", "Dark cloud", 3.0, 1375, "horsehead", 1.10, 1), ("pillars", "Pillars of Creation", "Stars are born here", 5.0, 5700, "pillars", 1.40, 1),
       ("helix", "Helix Nebula", "The last breath of a star", 5.7, 655, "helix", 1.0, 0), ("bubble", "Bubble Nebula", "Blown by one star", 7.0, 7100, "bubble", 1.40, 1), ("casa", "Cassiopeia A", "Exploded star", 10.0, 11000, "casa", 1.45, 0),
       ("crabneb", "Crab Nebula", "Star that exploded in 1054", 11.0, 6500, "crab", 1.06, 0), ("orionneb", "Orion Nebula", "Seen with the naked eye", 24.0, 1344, "orion", .95, 1), ("omega", "Omega Nebula", "Stars are born here", 40.0, 5500, "omega", 1.35, 1),
       ("lagoon", "Lagoon Nebula", "Stars are born here", 55.0, 4100, "lagoon", 1.0, 1), ("eagle", "Eagle Nebula", "Home of the Pillars", 70.0, 5700, "eagle", 1.0, 1), ("carina", "Carina Nebula", "Giant star factory", 460.0, 8500, "carina", 1.0, 1),
       ("tarantula", "Tarantula Nebula", "In another galaxy", 1860.0, 160000, "tarantula", 1.0, 1)]
CLU = [("pleiades", "Pleiades", "The Seven Sisters", 16.0, 444, None, 1, 0), ("xmastree", "Christmas Tree Cluster", "Young stars", 30.0, 2700, "xmastree", 1.0, 1), ("tuc47", "47 Tucanae", "Ball of old stars", 120.0, 13000, "tuc47", 1.0, 0),
       ("omegacen", "Omega Centauri", "10 million stars", 150.0, 17090, "omegacen", 1.0, 0)]
GAL = [("antennae", "Antennae Galaxies", "Two galaxies collide", 634000.0, 72e6, "antennae", 1.0, 0), ("tadpole", "Tadpole Galaxy", "With a long tail", 558000.0, 420e6, "tadpole", 1.05, 0)]
BIG = [("virgocluster", "Virgo Cluster", "1,500 galaxies", 14.4e6, 54e6), ("virgosuper", "Virgo Supercluster", "Our local supercluster", 147e6, None), ("void", "Boötes Void", "Almost nothing inside", 404e6, 700e6), ("laniakea", "Laniakea", "Our home supercluster", 520e6, None)]


def _add(key, name, tag, ly, far, sort, **k):
    D.add(key, name, "thing", tag, ly * LY, "", make=None, shapes=(), wide=1.0, top=None, see=.72, tall=False, about=True, more=True, ly=far, sort=sort, light=True, **k)


for L_, s_ in ((NEB, "nebula"), (CLU, "cluster"), (GAL, "galaxy")):
    for k_, n_, t_, ly_, far_, ph_, sp_, fu_ in L_:
        _add(k_, n_, t_, ly_, far_, s_, **(dict(photo=ph_, span=sp_, full=bool(fu_)) if ph_ else dict(cloud=k_)))
for k_, n_, t_, ly_, far_ in BIG:
    _add(k_, n_, t_, ly_, far_, "web", cloud=k_)
    D.A[k_]["see"] = .86
for k_, ph_, sp_ in (("gm51", "m51", 1.05), ("gm101", "m101", 1.05), ("gm104", "m104", 1.33), ("gngc1300", "ngc1300", 1.05), ("ghoag", "hoag", 1.28), ("gm81", "m81", 1.17), ("gm82", "m82", 1.0), ("gm33", "m33", 1.25), ("gcena", "cena", 1.5), ("gngc1275", "ngc1275", 1.0)):
    D.A[k_].update(light=True, photo=ph_, span=sp_, full=False)
D.A["universe"].update(light=True, cloud="universe", sort="web")
for k_ in DP.GALAXY:
    D.A[k_].update(sort="galaxy", see=.76)
for k_, f_ in (("crab", "crab"), ("orion", "orion")):        # the old drawn clouds become the real photos
    D.A[k_].update({q: D.A[f_ + "neb"][q] for q in ("light", "photo", "span", "full", "sort")})
D.add("makemake", "Makemake", "dwarf", "Dwarf planet", 1430, "charon", color=(1.15, .82, .66), artist=True, day=22.8)
D.add("eris", "Eris", "dwarf", "Farthest dwarf planet", 2326, "rhea", color=(1.05, 1.03, 1.0), artist=True)
D.add("uyscuti", "UY Scuti", "star", "Red supergiant", 911 * D.SUN, "star", temp=3550, suns=911, about=True)
D.add("pistol", "Pistol Star", "star", "Blue hypergiant", 306 * D.SUN, "star", temp=11800, suns=306, about=True)
NEBULA, CLUSTER, WEB = [q[0] for q in NEB], [q[0] for q in CLU], [q[0] for q in BIG] + ["universe"]


def body(key, pos, r, spin=0.0):
    """one entry for the list of balls"""
    import math
    q = D.A[key]
    a = math.radians(spin)
    if q.get("photo"):
        g = q["sort"] == "galaxy"
        return "light", dict(kind="photo", photo=q["photo"], full=q["full"], span=q["span"], pos=pos, r=r, yaw=(.16 if g else .30) * math.sin(a * 1.3), turn=(.16 if g else .05) * math.sin(a * .6), power=1.25 if g else 1.10)
    return "light", dict(kind="cloud", cloud=q["cloud"], pos=pos, r=r, rot=R.turn(8, spin * (.35 if key == "pleiades" else 1.0), 0) if key != "pleiades" else R.turn(0, 16 * math.sin(a), 0), power=1.7)


def ideas():
    """-> (family, key, title, things, number under the names or None, heroes)"""
    A, out = D.A, []
    small = ["ceres", "makemake", "pluto", "europa", "moon", "mercury", "titan", "mars", "venus", "earth"]
    giants = ["neptune", "uranus", "saturn", "jupiter"]
    stars = ["proxima", "sun", "sirius", "vega", "pollux", "arcturus", "aldebaran", "rigel", "antares", "betelgeuse", "uyscuti", "stephenson"]
    holes = ["sgra", "m87", "ton618", "bhphoenix"]
    neb, gal = ["catseye", "ring", "horsehead", "helix", "crabneb", "orionneb", "carina", "tarantula"], ["gsmc", "gm82", "gm51", "milkyway", "gm104", "gngc1300", "ghoag", "andromeda", "gm101", "antennae", "gic1101"]
    far = ["virgocluster", "virgosuper", "laniakea", "universe"]

    def put(fam, key, title, L, h, m=None):
        L = sorted([k for k in dict.fromkeys(L) if k in A and (not m or D.value(k, m) is not None)], key=lambda k: A[k]["km"])
        if len(L) >= 9:
            out.append((fam, key, title, L, m, [k for k in h if k in L][:4]))
    U = "universe"
    put(U, "all", "Universe Size Comparison: From Small Worlds to the Whole Universe", small + ["kepler22b"] + giants + [s for s in stars if s != "proxima"] + holes[:3] + neb + ["pleiades", "omegacen"] + [g for g in gal if g not in ("gsmc", "gngc1300")] + far + ["io", "ganymede", "butterfly", "pillars", "lagoon", "gm33", "antennae", "tadpole", "void"], ["saturn", "sun", "helix", "milkyway"])
    put(U, "earth", "From Earth to the Edge of the Universe: Real Size Comparison", ["moon", "earth", "neptune", "jupiter", "sun", "sirius", "rigel", "betelgeuse", "stephenson", "sgra", "ton618"] + neb + ["tuc47", "omegacen"] + gal + far, ["earth", "sun", "orionneb", "andromeda"])
    put("nebula", "all", "Nebula Size Comparison: From the Cat's Eye to the Tarantula", ["moon", "earth", "neptune", "jupiter", "sun", "sirius", "vega", "pollux", "aldebaran", "rigel", "betelgeuse", "stephenson", "sgra", "m87", "ton618"] + NEBULA + CLUSTER + ["gsmc", "glmc", "milkyway"], ["helix", "orionneb", "pillars", "carina"])
    put(U, "stars", "Stars and Nebulae Compared: The Real Size", ["earth", "jupiter"] + stars + NEBULA, ["betelgeuse", "helix", "orionneb", "sun"])
    put(U, "deep", "Galaxies and Superclusters Compared: How Big Is the Universe?", ["orionneb", "carina", "tarantula", "omegacen"] + [g for g in DP.GALAXY if g[1:] in ("smc", "lmc", "m82", "m64", "m33", "m51", "m81", "m104", "m83", "ngc1300", "cena", "hoag", "cartwheel", "m101", "ngc1275", "ngc6872", "ic1101", "ngc253", "gm87")] + ["milkyway", "andromeda", "antennae", "tadpole", "void"] + far, ["andromeda", "milkyway", "gm51", "laniakea"])
    put(U, "holes", "From Black Holes to the Whole Universe: Real Size Comparison", ["earth", "jupiter", "sun", "cygnus", "sgra", "bhm81", "m87", "bhn1600", "ton618", "bhphoenix"] + neb + gal[2:] + far, ["ton618", "sun", "milkyway", "helix"])
    put(U, "home", "Our Place in the Universe: From the Moon to Laniakea", ["moon", "earth", "neptune", "saturn", "jupiter", "proxima", "sun", "sirius", "sgra", "stephenson", "ton618", "helix", "pleiades", "orionneb", "eagle", "carina", "omegacen", "gsmc", "glmc", "gm33", "milkyway", "andromeda", "virgocluster", "virgosuper", "laniakea", "universe"], ["earth", "sun", "milkyway", "laniakea"])
    put(U, "colors", "The Most Beautiful Things in Space: Real Size Comparison", ["io", "earth", "neptune", "saturn", "jupiter", "sun", "pollux", "rigel", "antares", "m87", "ton618"] + NEBULA + CLUSTER + ["gm51", "gm104", "gm101", "gngc1300", "ghoag", "antennae", "gcartwheel", "andromeda", "tadpole"], ["saturn", "helix", "pillars", "gm51"])
    put("nebula", "born", "Where Stars Are Born: The Real Size of the Star Factories", ["sun", "stephenson", "horsehead", "pillars", "pleiades", "orionneb", "xmastree", "omega", "lagoon", "eagle", "carina", "tarantula", "bubble"], ["pillars", "orionneb", "eagle", "carina"])
    put("nebula", "dead", "How Stars Die: White Dwarfs, Black Holes and Nebulae in Real Size", ["siriusb", "earth", "sun", "cygnus", "gaia3", "sgra", "betelgeuse", "antares", "hourglass", "catseye", "ring", "butterfly", "helix", "casa", "crabneb"], ["helix", "crabneb", "butterfly", "ring"])
    put("nebula", "far", "How Far Are the Nebulae? The Real Distance From Earth", NEBULA + CLUSTER, ["helix", "orionneb", "pillars", "carina"], "ly")
    put("cluster", "all", "Star Clusters to Superclusters: The Real Size in 3D", ["earth", "jupiter", "sun", "sirius", "pollux", "rigel", "betelgeuse", "stephenson", "sgra", "ton618", "ring", "helix", "crabneb", "carina"] + CLUSTER + ["orionneb", "tarantula", "gsmc", "gm82", "gm51", "milkyway", "gm104", "andromeda", "gm101", "tadpole", "gic1101", "virgocluster", "virgosuper", "void", "laniakea", "universe"], ["omegacen", "pleiades", "virgocluster", "laniakea"])
    return out


def credits(keys):
    """the makers of the photos in one video"""
    c = {"crab": "crabneb", "orion": "orionneb"}
    return [f"{D.A[k]['name']}: {CREDIT[c.get(k, k)]}" for k in keys if D.A[k].get("photo")]
