"""Facts. Planets and big moons: NASA Planetary Fact Sheet (nssdc.gsfc.nasa.gov/planetary/factsheet, read 2026-12-31).
Small moons: NASA / JPL satellite tables. Stars, black holes and planets of other stars: published measurements, always shown with "about" (~).

km = diameter, g = gravity m/s2, day = one turn in hours (- = backwards), v = speed around its parent km/s, esc = escape velocity km/s, t = mean temperature C,
rho = density kg/m3, moons, au = million km from the Sun, year = days for one orbit, tilt = degrees, mass = 10^24 kg"""

import math

A = {}


def add(key, name, kind, tag, km, tex=None, **k):
    A[key] = dict(key=key, name=name, kind=kind, tag=tag, km=float(km), tex=key if tex is None else tex, **k)


add("sun", "Sun", "star", "Our star", 1391400, g=274, day=609.1, esc=617.6, t=5500, rho=1408, mass=1988400, temp=5772)
add("mercury", "Mercury", "rock", "Smallest planet", 4879, g=3.7, day=1407.6, v=47.4, esc=4.3, t=167, rho=5429, moons=0, au=57.9, year=88.0, tilt=0, mass=.330)
add("venus", "Venus", "air", "Hottest planet", 12104, g=8.9, day=-5832.5, v=35.0, esc=10.4, t=464, rho=5243, moons=0, au=108.2, year=224.7, tilt=177.4, mass=4.87)
add("earth", "Earth", "earth", "Our home", 12756, g=9.8, day=23.9, v=29.8, esc=11.2, t=15, rho=5514, moons=1, au=149.6, year=365.2, tilt=23.4, mass=5.97)
add("moon", "Moon", "rock", "Earth's moon", 3475, g=1.6, day=655.7, v=1.0, esc=2.4, t=-20, rho=3340, tilt=6.7, mass=.073, dist=384)
add("mars", "Mars", "air", "Red planet", 6792, g=3.7, day=24.6, v=24.1, esc=5.0, t=-65, rho=3934, moons=2, au=228.0, year=687.0, tilt=25.2, mass=.642)
add("jupiter", "Jupiter", "gas", "Gas giant", 142984, g=23.1, day=9.9, v=13.1, esc=59.5, t=-110, rho=1326, moons=95, au=778.5, year=4331, tilt=3.1, mass=1898)
add("saturn", "Saturn", "gas", "Ringed giant", 120536, g=9.0, day=10.7, v=9.7, esc=35.5, t=-140, rho=687, moons=274, au=1432.0, year=10747, tilt=26.7, mass=568)
add("uranus", "Uranus", "ice", "Ice giant", 51118, g=8.7, day=-17.2, v=6.8, esc=21.3, t=-195, rho=1270, moons=28, au=2867.0, year=30589, tilt=97.8, mass=86.8)
add("neptune", "Neptune", "ice", "Windiest planet", 49528, g=11.0, day=16.1, v=5.4, esc=23.5, t=-200, rho=1638, moons=16, au=4515.0, year=59800, tilt=28.3, mass=102)
add("pluto", "Pluto", "dwarf", "Dwarf planet", 2376, g=.6, day=-153.3, v=4.7, esc=1.2, t=-225, rho=1850, moons=5, au=5906.4, year=90560, tilt=119.5, mass=.0130)
add("io", "Io", "moonlet", "Volcano moon", 3643, g=1.80, day=42.5, v=17.3, esc=2.6, rho=3530, mass=.0893, dist=422)
add("europa", "Europa", "moonlet", "Hidden ocean", 3122, g=1.31, day=85.2, v=13.7, esc=2.0, rho=3010, mass=.0480, dist=671)
add("ganymede", "Ganymede", "moonlet", "Biggest moon", 5262, g=1.43, day=171.7, v=10.9, esc=2.7, rho=1940, mass=.1482, dist=1070)
add("callisto", "Callisto", "moonlet", "Most craters", 4821, g=1.24, day=400.5, v=8.2, esc=2.4, rho=1830, mass=.1076, dist=1883)
add("titan", "Titan", "air", "Methane lakes", 5150, g=1.35, day=382.7, v=5.6, esc=2.6, t=-179, rho=1881, mass=.1346, dist=1222)
add("triton", "Triton", "moonlet", "Orbits backwards", 2705, g=.78, day=-141.0, v=4.4, esc=1.5, t=-235, rho=2050, mass=.0215, dist=355)
add("ceres", "Ceres", "dwarf", "Asteroid belt", 939, g=.26, day=9.1, v=17.9, esc=.5, rho=2600, mass=.00094, au=414.0, year=1680)
add("charon", "Charon", "moonlet", "Pluto's moon", 1212, g=.288, day=153.3, esc=.59, rho=1702, dist=19.6)
add("enceladus", "Enceladus", "moonlet", "Ice fountains", 504, g=.113, day=32.9, v=12.6, esc=.24, rho=1609, dist=238)
add("mimas", "Mimas", "moonlet", "Giant crater", 396, g=.064, day=22.6, v=14.3, esc=.16, rho=1149, dist=186)
add("tethys", "Tethys", "moonlet", "Ice moon", 1062, g=.146, day=45.3, v=11.4, esc=.39, rho=984, dist=295)
add("dione", "Dione", "moonlet", "Ice cliffs", 1123, g=.232, day=65.7, v=10.0, esc=.51, rho=1478, dist=377)
add("rhea", "Rhea", "moonlet", "Saturn's 2nd", 1527, g=.264, day=108.4, v=8.5, esc=.64, rho=1236, dist=527)
add("iapetus", "Iapetus", "moonlet", "Two colors", 1469, g=.223, day=1903.7, v=3.3, esc=.57, rho=1088, dist=3561)
add("vesta", "Vesta", "dwarf", "Asteroid", 525, g=.25, day=5.34, v=19.3, esc=.36, rho=3456, au=353.0, year=1325)

SUN = 1391400
for k, n, tag, r, temp in (("proxima", "Proxima Centauri", "Nearest star", .154, 2990), ("barnard", "Barnard's Star", "Red dwarf", .187, 3200), ("siriusb", "Sirius B", "White dwarf", .0084, 25000),
                           ("alphacen", "Alpha Centauri A", "Sun's neighbor", 1.22, 5790), ("sirius", "Sirius A", "Brightest star", 1.71, 9940), ("vega", "Vega", "Summer star", 2.5, 9600),
                           ("pollux", "Pollux", "Orange giant", 9.06, 4800), ("arcturus", "Arcturus", "Red giant", 25.4, 4290), ("aldebaran", "Aldebaran", "Eye of the bull", 45, 3900),
                           ("polaris", "Polaris", "North Star", 46, 6000), ("canopus", "Canopus", "2nd brightest", 73, 7400), ("rigel", "Rigel", "Blue supergiant", 79, 12100), ("deneb", "Deneb", "White supergiant", 138, 8900), ("mira", "Mira", "Pulsing red giant", 367, 3055), ("antares", "Antares", "Red supergiant", 680, 3660),
                           ("betelgeuse", "Betelgeuse", "May explode", 764, 3600), ("mucephei", "Mu Cephei", "Garnet Star", 972, 3750), ("vycma", "VY Canis Majoris", "Hypergiant", 1420, 3490),
                           ("woh", "WOH G64", "Hypergiant", 1540, 3400), ("stephenson", "Stephenson 2-18", "Maybe the largest", 2150, 3200)):
    add(k, n, "star", tag, r * SUN, "star", temp=temp, suns=r, about=True)
A["sun"].update(suns=1.0)

for k, n, tag, m in (("cygnus", "Cygnus X-1", "First ever found", 21), ("gaia3", "Gaia BH3", "Sleeping giant", 33), ("sgra", "Sagittarius A*", "Milky Way's heart", 4.3e6), ("m31", "Andromeda's core", "Our neighbor", 1.4e8),
                     ("m87", "M87*", "First photo", 6.5e9), ("oj287", "OJ 287", "Double black hole", 1.8e10), ("holm15", "Holmberg 15A*", "Monster", 4.0e10), ("ton618", "TON 618", "Ultramassive", 6.6e10)):
    add(k, n, "hole", tag, 5.906 * m, "", suns_mass=m, about=True)

for k, n, tag, e, t, tex, col in (("trappist1e", "TRAPPIST-1 e", "Maybe livable", .92, -22, "earth", (1.0, .80, .72)), ("proximab", "Proxima b", "Nearest exoplanet", 1.07, -39, "mars", (.8, .75, .9)), ("kepler22b", "Kepler-22b", "Water world?", 2.1, None, "neptune", (.9, 1.5, 1.2)),
                                  ("cancri", "55 Cancri e", "Lava world", 1.87, 2000, "venus_ground", (1.3, .75, .5)), ("hd189", "HD 189733 b", "Glass rain", 12.7, 930, "neptune", (.8, 1.0, 1.1)), ("wasp12", "WASP-12b", "Eaten by its star", 21.0, 2200, "jupiter", (.62, .30, .26)),
                                  ("kelt9", "KELT-9b", "Hottest planet known", 21.2, 4300, "venus", (1.4, 1.1, 1.3)), ("tres2", "TrES-2b", "Darkest planet", 14.2, 1100, "jupiter", (.10, .07, .09)), ("peg51", "51 Pegasi b", "First hot Jupiter", 14.2, 1000, "saturn", (1.1, .75, .55))):
    add(k, n, "exo", tag, e * 12742, tex, color=col, about=True, artist=True, **({"t": t} if t is not None else {}))

LY = 9.4607e12                                               # km in a light-year
# mean distance from the Sun in km (planets: NASA Planetary Fact Sheets) or from the planet (moons); stars and galaxies: published distances, always "about"
FAR = dict(mercury=57909000, venus=108210000, earth=149598000, mars=227956000, vesta=353e6, ceres=414e6, jupiter=778479000, saturn=1432041000, uranus=2867043000, neptune=4515e6, pluto=5906.4e6,
           moon=384400, io=421800, europa=671100, ganymede=1070400, callisto=1882700, mimas=185540, enceladus=238040, tethys=294670, dione=377420, rhea=527070, titan=1221870, iapetus=3560840, triton=354759, charon=19591)
LIGHT = dict(proxima=4.25, alphacen=4.37, barnard=5.96, sirius=8.6, siriusb=8.6, vega=25, pollux=34, arcturus=37, aldebaran=65, canopus=310, polaris=430, betelgeuse=640, antares=550, rigel=860, mucephei=2800, vycma=3800, stephenson=19000, woh=160000,
             orion=1344, crab=6500, gaia3=1926, cygnus=7200, sgra=26700, andromeda=2.5e6, m31=2.5e6, m87=53e6)


def number_km(d):
    """a distance in km, rounded as well as the mean orbit is known"""
    return f"{round(d, -3):,.0f} km" if d >= 1e5 else f"{round(d, -2):,.0f} km"


def far(key):
    """the distance in km, with all its digits; very large numbers as words"""
    if key in FAR:
        return ("~" if key in ("vesta", "ceres") else "") + f"{FAR[key]:,.0f} km"
    x = LIGHT[key] * LY
    for lim, w in ((1e15, (1e12, "trillion")), (1e18, (1e15, "quadrillion")), (1e21, (1e18, "quintillion")), (1e24, (1e21, "sextillion"))):
        if x < lim:
            v = x / w[0]
            v = round(v, 1 - int(math.floor(math.log10(v))))                                     # two digits are known
            return f"~{v:,.0f} {w[1]} km" if v >= 10 else f"~{v:,.1f} {w[1]} km"
    return ""


PLANETS = ["mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"]
SETS = {"planets": PLANETS, "rocky": ["mercury", "venus", "earth", "moon", "mars", "pluto"], "giants": ["jupiter", "saturn", "uranus", "neptune", "earth"],
        "bigmoons": ["moon", "io", "europa", "ganymede", "callisto", "titan", "triton"], "jupitermoons": ["io", "europa", "ganymede", "callisto", "moon"],
        "saturnmoons": ["mimas", "enceladus", "tethys", "dione", "rhea", "iapetus", "titan"], "small": ["vesta", "ceres", "charon", "pluto", "triton", "moon"],
        "ocean": ["enceladus", "europa", "ganymede", "callisto", "titan", "earth"], "stars": [k for k, q in A.items() if q["kind"] == "star"], "holes": [k for k, q in A.items() if q["kind"] == "hole"],
        "exo": ["earth", "jupiter"] + [k for k, q in A.items() if q["kind"] == "exo"], "all": PLANETS + ["moon", "pluto", "ceres", "io", "europa", "ganymede", "callisto", "titan", "triton", "sun"]}

# number that can be ranked: name, question, unit, digits, words of the title
METRIC = {"day": ("One turn", "How long is a day?", "hours", 1, "One Turn"), "ly": ("Distance", "How far is it?", "light-years", 1, "Distance From Earth"), "moid": ("Closest way", "How close can it come?", "million km", 2, "Closest to Earth's Orbit"),
          "g": ("Gravity", "Where are you the heaviest?", "m/s²", 1, "Gravity"), "esc": ("Escape speed", "How fast to fly away?", "km/s", 1, "Escape Speed"), "v": ("Orbit speed", "Which one is the fastest?", "km/s", 1, "Speed"),
          "moons": ("Moons", "Who has the most moons?", "moons", 0, "Moons"), "rho": ("Density", "Which one would float?", "g/cm³", 2, "Density"), "au": ("Distance from the Sun", "How far is it?", "million km", 0, "Distance"),
          "year": ("Length of a year", "How long is one year?", "years", 1, "Year Length"), "jump": ("Your best jump", "How high can you jump?", "m", 1, "Jump Height"), "kg": ("A 70 kg human", "What would you weigh?", "kg", 0, "Your Weight"),
          "heat": ("Temperature", "Hot or cold?", "°C", 0, "Temperature"), "km": ("Size", "Which one is bigger?", "km", 0, "Size")}


def value(key, m):
    """the number of one world, None if it is not known"""
    q = A[key]
    if m == "jump":
        return .5 * 9.8 / q["g"] if q.get("g") and q["kind"] not in ("star", "hole", "gas", "ice") else None            # half a metre on Earth; the giants have no ground
    if m == "kg":
        return 70 * q["g"] / 9.8 if q.get("g") and q["kind"] != "star" else None
    if m == "rho":
        return q["rho"] / 1000 if q.get("rho") else None
    if m == "year":
        return q["year"] / 365.25 if q.get("year") else None
    if m == "heat":
        return q.get("t")
    v = q.get(m)
    return abs(v) if v is not None else None


def show(v, digits, unit=""):
    t = f"{v:,.{digits}f}"
    if digits and abs(v) < 1 and v:
        t = f"{v:.2g}" if abs(v) >= .001 else f"{v:.5f}"
    if t in ("1", "1.0") and unit in ("years", "Earths", "moons"):
        return "1 " + unit[:-1]
    return (t + (" " if unit and unit[0] != "°" else "") + unit).strip()


def big(q):
    """diameter in words"""
    km, pre = q["km"], "~" if q.get("about") else ""
    if q.get("about") and 1000 <= km < 1e6:
        km = round(km, 2 - int(math.floor(math.log10(km))))  # three digits are known
    if km >= 1e9:
        return f"{pre}{km / 1e9:,.1f} billion km" if km < 1e11 else f"{pre}{km / 1e9:,.0f} billion km"
    if km >= 1e6:
        return f"{pre}{km / 1e6:,.2f} million km" if km < 1e7 else f"{pre}{km / 1e6:,.0f} million km"
    return f"{pre}{km:,.0f} km" if km >= 100 else f"{pre}{km:,.0f} km"
