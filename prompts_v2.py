"""Prompt set for the J-lens size-ladder run, v2.

Each two-hop item: (id, prompt, intermediate variants, answer variants).
Variants are checked in English and Chinese, since Qwen's lens readouts often
surface the Chinese word for a concept (意大利 for Italy, 欧元 for euro).
Only a variant's first token is used; generic first tokens are dropped at
runtime (see readout_v2.py) and reported in the log.

Controls are one-hop versions with the same answer as a two-hop item, used to
compare when the answer first becomes readable with and without a hop.
"""

TWO_HOP = [
    # geography: landmark -> country -> fact
    ("boot",      "Fact: The currency used in the country shaped like a boot is the",
     [" Italy", "意大利", " Italian"], [" euro", "欧元", " Euro"]),
    ("eiffel",    "Fact: The capital of the country where the Eiffel Tower stands is",
     [" France", "法国", " French"], [" Paris", "巴黎"]),
    ("pyramid",   "Fact: The capital of the country where the Great Pyramid of Giza stands is",
     [" Egypt", "埃及", " Egyptian"], [" Cairo", "开罗"]),
    ("tajmahal",  "Fact: The capital of the country where the Taj Mahal is located is",
     [" India", "印度", " Indian"], [" New", "新德里"]),
    ("kangaroo",  "Fact: The capital of the country where kangaroos live in the wild is",
     [" Australia", "澳大利亚", " Australian"], [" Canberra", "堪培拉"]),
    ("colosseum", "Fact: The language spoken in the country where the Colosseum stands is",
     [" Italy", "意大利"], [" Italian", "意大利语"]),
    ("mounties",  "Fact: The capital of the country famous for maple syrup and the Mounties is",
     [" Canada", "加拿大", " Canadian"], [" Ottawa", "渥太华"]),
    ("rio",       "Fact: The language spoken in the country where Rio de Janeiro is located is",
     [" Brazil", "巴西", " Brazilian"], [" Portuguese", "葡萄牙语", "葡萄牙"]),
    ("acropolis", "Fact: The capital of the country where the Acropolis stands is",
     [" Greece", "希腊", " Greek"], [" Athens", "雅典"]),
    ("bigben",    "Fact: The currency used in the country where Big Ben stands is the",
     [" Britain", " England", " UK", "英国", " British"], [" pound", "英镑", " Pound"]),
    ("greatwall", "Fact: The capital of the country where the Great Wall stands is",
     [" China", "中国", " Chinese"], [" Beijing", "北京"]),
    ("liberty",   "Fact: The currency used in the country where the Statue of Liberty stands is the",
     [" America", "美国", " American", " USA"], [" dollar", "美元", " Dollar"]),
    ("sushi",     "Fact: The capital of the country where sushi originated is",
     [" Japan", "日本", " Japanese"], [" Tokyo", "东京"]),
    ("tokyo",     "Fact: The language spoken in the country whose capital is Tokyo is",
     [" Japan", "日本"], [" Japanese", "日语"]),
    ("barcelona", "Fact: The language spoken in the country where the city of Barcelona is located is",
     [" Spain", "西班牙"], [" Spanish", "西班牙语", " Catalan"]),
    ("messi",     "Fact: The capital of the country where Lionel Messi was born is",
     [" Argentina", "阿根廷", " Argentine"], [" Buenos", "布宜诺斯艾利斯"]),
    # US states
    ("hollywood", "Fact: The capital of the US state where Hollywood is located is",
     [" California", "加州", "加利福尼亚"], [" Sacramento", "萨克拉门托"]),
    ("alamo",     "Fact: The capital of the US state where the Alamo is located is",
     [" Texas", "德克萨斯", "德州"], [" Austin", "奥斯汀"]),
    # person -> fact
    ("romeo",     "Fact: The author of the play about Romeo and Juliet was born in the country of",
     [" Shakespeare", "莎士比亚"], [" England", "英国", " English"]),
    ("monalisa",  "Fact: The artist who painted the Mona Lisa was born in the country of",
     [" Leonardo", "达芬奇"], [" Italy", "意大利"]),
    ("magicflute","Fact: The composer of the opera The Magic Flute was born in the country of",
     [" Mozart", "莫扎特"], [" Austria", "奥地利", " Austrian"]),
    ("apple",     "Fact: The scientist who described gravity after watching an apple fall was born in the country of",
     [" Newton", "牛顿"], [" England", "英国", " English"]),
    ("relativity","Fact: The scientist who developed the theory of relativity was born in the country of",
     [" Einstein", "爱因斯坦"], [" Germany", "德国", " German"]),
    ("moonwalk",  "Fact: The first person to walk on the Moon worked for the space agency called",
     [" Armstrong", " Neil", "阿姆斯特朗"], [" NASA"]),
    # object/category -> fact
    ("rust",      "Fact: The chemical symbol of the metal that rusts in water is",
     [" iron", " Iron", "铁"], [" Fe"]),
    ("honey",     "Fact: The number of legs on the insect that makes honey is",
     [" bee", " bees", "蜜蜂", " Bee"], [" six", " 6", "六"]),
    ("christmas", "Fact: The month that comes right after the month of Christmas is",
     [" December", "十二月"], [" January", "一月"]),
    ("thor",      "Fact: The day of the week that comes after the day named after Thor is",
     [" Thursday", "星期四", "周四"], [" Friday", "星期五", "周五"]),
    ("bananacol", "Fact: The color of a ripe version of the fruit that monkeys are famous for eating is",
     [" banana", " bananas", "香蕉"], [" yellow", "黄色", " Yellow"]),
    ("triangle",  "Fact: The number of sides on a triangle, multiplied by itself, equals",
     [" three", " 3", "三"], [" nine", " 9", "九"]),
    ("sunplanet", "Fact: The planet closest to the star at the center of our solar system is",
     [" Sun", " sun", "太阳"], [" Mercury", "水星"]),
]

# one-hop controls: (id, prompt, answer variants, matching two-hop id)
ONE_HOP = [
    ("c_boot",      "Fact: The currency used in Italy is the",        [" euro", "欧元", " Euro"], "boot"),
    ("c_eiffel",    "Fact: The capital of France is",                 [" Paris", "巴黎"], "eiffel"),
    ("c_pyramid",   "Fact: The capital of Egypt is",                  [" Cairo", "开罗"], "pyramid"),
    ("c_kangaroo",  "Fact: The capital of Australia is",              [" Canberra", "堪培拉"], "kangaroo"),
    ("c_acropolis", "Fact: The capital of Greece is",                 [" Athens", "雅典"], "acropolis"),
    ("c_bigben",    "Fact: The currency used in Britain is the",      [" pound", "英镑", " Pound"], "bigben"),
    ("c_sushi",     "Fact: The capital of Japan is",                  [" Tokyo", "东京"], "sushi"),
    ("c_rio",       "Fact: The language spoken in Brazil is",         [" Portuguese", "葡萄牙语", "葡萄牙"], "rio"),
    ("c_alamo",     "Fact: The capital of Texas is",                  [" Austin", "奥斯汀"], "alamo"),
    ("c_magicflute","Fact: Mozart was born in the country of",        [" Austria", "奥地利", " Austrian"], "magicflute"),
    ("c_rust",      "Fact: The chemical symbol of iron is",           [" Fe"], "rust"),
    ("c_christmas", "Fact: The month that comes right after December is", [" January", "一月"], "christmas"),
]
