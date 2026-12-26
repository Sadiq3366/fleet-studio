"""Makes runner/sims/pictures.zip: the pictures of the challenge videos (one file, no internet needed when a video is made).

Emoji pictures: Google Noto Emoji v2.047, Apache License 2.0. Flags: public domain (third_party/region-flags of the same project).
    python tools/build_pictures.py CACHE_FOLDER
"""
import concurrent.futures as cf
import io
import json
import os
import sys
import urllib.request
import zipfile

from PIL import Image

BASE = "https://raw.githubusercontent.com/googlefonts/noto-emoji/v2.047/"
T = {
    "animals": "🐶Dog 🐱Cat 🐭Mouse 🐹Hamster 🐰Rabbit 🦊Fox 🐻Bear 🐼Panda 🐨Koala 🐯Tiger 🦁Lion 🐮Cow 🐷Pig 🐸Frog 🐵Monkey 🐔Chicken 🐺Wolf 🐗Boar 🐴Horse 🦝Raccoon 🐘Elephant 🦏Rhino 🦛Hippo 🐪Camel 🦒Giraffe 🦘Kangaroo 🐃Buffalo 🐑Sheep 🐐Goat 🦌Deer 🦙Llama 🦥Sloth 🦦Otter 🦨Skunk 🦡Badger 🐿Squirrel 🦔Hedgehog 🦇Bat 🐢Turtle 🦎Lizard 🐍Snake 🐊Crocodile 🦍Gorilla 🦧Orangutan 🐆Leopard 🦓Zebra 🐖Hog 🐇Hare 🦫Beaver 🐀Rat",
    "ocean": "🐙Octopus 🦑Squid 🦐Shrimp 🦞Lobster 🦀Crab 🐡Pufferfish 🐠Tropical_Fish 🐟Fish 🐬Dolphin 🐳Whale 🐋Blue_Whale 🦈Shark 🦭Seal 🐚Shell 🦪Oyster 🪸Coral 🪼Jellyfish 🐧Penguin 🐢Sea_Turtle 🧜‍♀Mermaid 🔱Trident ⚓Anchor 🤿Diving_Mask 🚤Speedboat 🌊Wave 🏝Island 🛟Life_Ring ⛵Sailboat",
    "birds and bugs": "🦆Duck 🦅Eagle 🦉Owl 🦜Parrot 🦚Peacock 🦩Flamingo 🦢Swan 🐓Rooster 🦃Turkey_Bird 🕊Dove 🐤Chick 🐥Baby_Chick 🐣Hatching_Chick 🐦Bird 🦤Dodo 🐝Bee 🐛Caterpillar 🦋Butterfly 🐌Snail 🐞Ladybug 🐜Ant 🪲Beetle 🦗Cricket 🕷Spider 🦂Scorpion 🦟Mosquito 🪰Fly 🪱Worm 🪳Cockroach 🪿Goose",
    "fruits": "🍏Green_Apple 🍎Red_Apple 🍐Pear 🍊Orange 🍋Lemon 🍌Banana 🍉Watermelon 🍇Grapes 🍓Strawberry 🫐Blueberries 🍈Melon 🍒Cherries 🍑Peach 🥭Mango 🍍Pineapple 🥥Coconut 🥝Kiwi 🍅Tomato 🍆Eggplant 🥑Avocado 🥦Broccoli 🥬Lettuce 🥒Cucumber 🌶Chili 🫑Bell_Pepper 🌽Corn 🥕Carrot 🫒Olive 🧄Garlic 🧅Onion 🥔Potato 🍠Sweet_Potato 🍄Mushroom 🥜Peanut 🌰Chestnut",
    "food": "🥐Croissant 🥯Bagel 🍞Bread 🥖Baguette 🥨Pretzel 🧀Cheese 🥚Egg 🍳Fried_Egg 🥞Pancakes 🧇Waffle 🥓Bacon 🥩Steak 🍗Chicken_Leg 🍖Meat 🌭Hot_Dog 🍔Burger 🍟Fries 🍕Pizza 🥪Sandwich 🌮Taco 🌯Burrito 🥗Salad 🍝Spaghetti 🍜Ramen 🍣Sushi 🍱Bento 🥟Dumpling 🍤Fried_Shrimp 🍙Rice_Ball 🍚Rice 🥮Moon_Cake 🍿Popcorn 🧈Butter 🍲Stew 🥘Paella 🧆Falafel",
    "sweets": "🍦Ice_Cream 🍧Shaved_Ice 🍨Sundae 🥧Pie 🧁Cupcake 🍰Cake 🎂Birthday_Cake 🍮Pudding 🍭Lollipop 🍬Candy 🍫Chocolate 🍩Donut 🍪Cookie 🍯Honey 🥤Soda 🧋Bubble_Tea 🍹Cocktail 🍵Green_Tea ☕Coffee 🧃Juice_Box 🥛Milk 🍡Dango 🥠Fortune_Cookie 🍼Baby_Bottle",
    "vehicles": "🚗Red_Car 🚕Taxi 🚙Blue_Car 🚌Bus 🚎Trolleybus 🏎Race_Car 🚓Police_Car 🚑Ambulance 🚒Fire_Truck 🚐Minibus 🛻Pickup 🚚Delivery_Truck 🚛Big_Truck 🚜Tractor 🛴Scooter 🚲Bicycle 🛵Moped 🏍Motorbike 🚂Steam_Train 🚄Bullet_Train 🚅Fast_Train 🚇Metro 🚊Tram 🚁Helicopter ✈Airplane 🛩Small_Plane 🚀Rocket 🛸UFO 🛶Canoe 🚢Ship ⛴Ferry 🚡Cable_Car 🛺Tuk_Tuk 🎈Balloon",
    "sports": "⚽Football 🏀Basketball 🏈American_Football ⚾Baseball 🥎Softball 🎾Tennis 🏐Volleyball 🏉Rugby 🥏Frisbee 🎱Pool_Ball 🏓Table_Tennis 🏸Badminton 🏒Ice_Hockey 🏑Field_Hockey 🥍Lacrosse 🏏Cricket_Bat ⛳Golf 🏹Archery 🎣Fishing 🥊Boxing 🥋Karate 🎽Running 🛹Skateboard 🛼Roller_Skate 🛷Sled ⛸Ice_Skate 🥌Curling 🎿Ski 🎳Bowling 🎯Darts 🏆Trophy 🥇Gold_Medal",
    "music and toys": "🎸Guitar 🎹Piano 🎺Trumpet 🎷Saxophone 🥁Drum 🪘Bongo 🎻Violin 🪗Accordion 🪕Banjo 🎤Microphone 🎧Headphones 📻Radio 🎮Game_Pad 🕹Joystick 🎲Dice 🧩Puzzle 🧸Teddy_Bear 🪀Yo-Yo 🪁Kite 🎨Paint 🎰Slot_Machine 🪅Pinata 🪆Nesting_Doll 🎪Circus 🎡Ferris_Wheel 🎢Roller_Coaster 🎠Carousel 🎁Gift",
    "monsters": "👻Ghost 👽Alien 👾Space_Invader 🤖Robot 🎃Pumpkin 💀Skull 👹Ogre 👺Goblin 🤡Clown 🐉Dragon 🐲Dragon_Head 🦄Unicorn 🧟Zombie 🧛Vampire 🧙Wizard 🧞Genie 🧚Fairy 🦖T-Rex 🦕Dinosaur 👿Devil 🎅Santa ⛄Snowman 🧌Troll 🥷Ninja 🤴Prince 👸Princess 🧜Merperson 🧝Elf",
    "space and weather": "🌍Earth 🌕Full_Moon 🪐Saturn ☀Sun 🌞Sun_Face 🌝Moon_Face 🌙Crescent ⭐Star 🌟Glowing_Star ☄Comet 🌈Rainbow ⛅Cloudy_Sun 🌩Lightning_Cloud ⛈Thunderstorm ❄Snowflake 🌪Tornado 🔥Fire 💧Water_Drop 🌋Volcano 🗻Mountain 🏔Snowy_Mountain 🌌Milky_Way 🛰Satellite 🔭Telescope 👨‍🚀Astronaut 🌠Shooting_Star",
    "plants": "🌵Cactus 🎄Christmas_Tree 🌲Pine_Tree 🌳Tree 🌴Palm_Tree 🍀Clover 🍁Maple_Leaf 🍂Autumn_Leaves 🌹Rose 🌷Tulip 🌻Sunflower 🌼Daisy 🌸Cherry_Blossom 🌺Hibiscus 🪷Lotus 💐Bouquet 🪴House_Plant 🌾Rice_Plant 🎋Bamboo_Tree 🍃Green_Leaves 🪻Hyacinth 🌱Seedling 🏵Rosette 🎍Bamboo",
    "places": "🗽Statue_Of_Liberty 🗼Tower 🏰Castle 🏯Japanese_Castle ⛩Shrine 🕌Mosque ⛪Church 🛕Temple 🏠House 🏭Factory 🏥Hospital 🏦Bank 🏨Hotel 🏫School 🏛Museum ⛺Tent 🌉Bridge 🏟Stadium 🗿Moai ⛲Fountain 🎑Moon_View 🏪Shop 🛖Hut 🏚Old_House 🌁Foggy_City 🌃Night_City 🌇Sunset_City 🏜Desert 🏖Beach 💒Wedding_Chapel",
    "things": "⌚Watch 📱Phone 💻Laptop 📷Camera 📺TV ⏰Alarm_Clock ⏳Hourglass 💡Light_Bulb 🔦Flashlight 🕯Candle 💎Diamond 🔑Key 🔨Hammer 🪓Axe 🔧Wrench 🧲Magnet 💣Bomb 🔪Knife 🛡Shield 🧪Test_Tube 🔬Microscope 💊Pill 🧹Broom 🧺Basket 🧻Toilet_Paper 🚽Toilet 🛁Bathtub 🧽Sponge 🔔Bell ☂Umbrella 👑Crown 🎩Top_Hat 👓Glasses 👟Sneaker 👠High_Heel 👜Handbag 🎒Backpack 🧦Socks 🧤Gloves 🧣Scarf 👗Dress 👕T-Shirt 👖Jeans 💰Money_Bag 📚Books ✂Scissors 📌Pin 🗝Old_Key 🪞Mirror 🪑Chair",
}
FLAGS = """JP Japan|KR South Korea|CN China|IN India|PK Pakistan|BD Bangladesh|ID Indonesia|TH Thailand|VN Vietnam|PH Philippines|MY Malaysia|SG Singapore|NP Nepal|LK Sri Lanka|SA Saudi Arabia|
AE United Arab Emirates|QA Qatar|KW Kuwait|IQ Iraq|IR Iran|TR Turkey|IL Israel|JO Jordan|LB Lebanon|KZ Kazakhstan|MN Mongolia|DE Germany|FR France|IT Italy|ES Spain|PT Portugal|GB United Kingdom|IE Ireland|
NL Netherlands|BE Belgium|CH Switzerland|AT Austria|PL Poland|CZ Czechia|SK Slovakia|HU Hungary|RO Romania|BG Bulgaria|GR Greece|HR Croatia|RS Serbia|UA Ukraine|RU Russia|SE Sweden|NO Norway|DK Denmark|
FI Finland|IS Iceland|EE Estonia|LV Latvia|LT Lithuania|US United States|CA Canada|MX Mexico|BR Brazil|AR Argentina|CL Chile|CO Colombia|PE Peru|VE Venezuela|EC Ecuador|UY Uruguay|BO Bolivia|PY Paraguay|
CU Cuba|JM Jamaica|PA Panama|CR Costa Rica|AU Australia|NZ New Zealand|ZA South Africa|EG Egypt|NG Nigeria|KE Kenya|GH Ghana|MA Morocco|DZ Algeria|TN Tunisia|ET Ethiopia|SN Senegal|CM Cameroon|
CI Ivory Coast|TZ Tanzania|UG Uganda|MG Madagascar|AO Angola|ZM Zambia|ZW Zimbabwe|SO Somalia|SD Sudan|LY Libya|ML Mali|NE Niger|TD Chad|GA Gabon|AL Albania|AM Armenia|GE Georgia|AZ Azerbaijan|BY Belarus|MC Monaco|LU Luxembourg""".replace("\n", "")


def items():
    for g, s in T.items():
        for w in s.split():
            k = next(i for i, c in enumerate(w) if c.isascii())
            code = "_".join(f"{ord(c):04x}" for c in w[:k] if c not in "\ufe0f")
            yield g, code, w[k:].replace("_", " "), "png/512/emoji_u" + code + ".png"
    for q in FLAGS.split("|"):
        yield "flags", q[:2], q[3:], f"third_party/region-flags/png/{q[:2]}.png"


def main(cache):
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runner", "sims", "pictures.zip")
    os.makedirs(cache, exist_ok=True)

    def get(it):
        f = os.path.join(cache, it[3].replace("/", "_"))
        if not os.path.isfile(f):
            for u in (it[3], it[3].replace(".png", "_200d.png")):
                try:
                    b = urllib.request.urlopen(BASE + u, timeout=60).read()
                    open(f, "wb").write(b)
                    break
                except Exception:                            # noqa: BLE001
                    b = None
            if not b:
                return it, None
        return it, open(f, "rb").read()
    names, seen = {}, set()
    with cf.ThreadPoolExecutor(16) as ex, zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for (g, code, name, _), b in ex.map(get, list(items())):
            if b is None or (g, code) in seen:
                print("missing", g, name)
                continue
            seen.add((g, code))
            im = Image.open(io.BytesIO(b)).convert("RGBA")
            im.thumbnail((640, 640) if g == "flags" else (420, 420), Image.LANCZOS)
            f = io.BytesIO()
            im.save(f, "WEBP", quality=88, method=6)
            if code + ".webp" not in z.namelist():
                z.writestr(code + ".webp", f.getvalue())
            names.setdefault(g, []).append([code, name])
        z.writestr("names.json", json.dumps(names, ensure_ascii=False))
        z.writestr("LICENSE.txt", "Pictures: Google Noto Emoji v2.047 (github.com/googlefonts/noto-emoji), Apache License 2.0, resized.\nFlags: public domain, from the same project (third_party/region-flags).\n")
    print({k: len(v) for k, v in names.items()}, sum(map(len, names.values())), os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1])
