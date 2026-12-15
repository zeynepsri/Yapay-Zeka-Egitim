"""
Sentetik Türkçe restoran yorumu üreticisi (Dünya 15'teki üreticinin sadeleştirilmiş kuzeni).

    from yorumlar import yorum_uret, veri_seti
    metinler, etiketler = veri_seti(1000, tohum=1)      # etiket: 1 olumlu, 0 olumsuz
"""
import numpy as np

KONULAR = {
    "yemekler": ("lezzetli", "lezzetsiz"), "servis": ("hızlı", "yavaş"), "garson": ("kibar", "kaba"),
    "fiyatlar": ("uygun", "pahalı"), "porsiyonlar": ("doyurucu", "küçük"), "mekan": ("temiz", "kirli"),
    "tatlılar": ("taze", "bayat"), "atmosfer": ("huzurlu", "gürültülü"), "kahve": ("sıcak", "soğuk"),
    "çorba": ("nefis", "tuzlu"), "manzara": ("büyüleyici", "sıkıcı"), "müzik": ("keyifli", "rahatsız edici"),
}
GENEL_OLUMLU = ["harika", "güzel", "mükemmel", "başarılı", "muhteşem", "şahane"]
GENEL_OLUMSUZ = ["kötü", "berbat", "vasat", "rezalet", "felaket", "kötüydü bence"]
PEKISTIRME = ["çok", "gerçekten", "oldukça", "aşırı", "fazlasıyla", "", "", ""]


def _gecmis(sifat):
    if " " in sifat:
        return sifat
    son = [h for h in sifat if h in "aeıioöuü"][-1]
    u = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[son]
    if sifat[-1] in "aeıioöuü":
        return sifat + "yd" + u
    return sifat + ("t" if sifat[-1] in "fstkçşhp" else "d") + u


def _yargi(rng):
    konu = rng.choice(list(KONULAR))
    olumlu = rng.random() < 0.5
    sifat = rng.choice(GENEL_OLUMLU if olumlu else GENEL_OLUMSUZ) if rng.random() < 0.3 else KONULAR[konu][0 if olumlu else 1]
    if rng.random() < 0.3 and " " not in sifat:
        return f"{konu} {'hiç ' if rng.random() < 0.5 else ''}{sifat} değildi", int(not olumlu)
    pek = rng.choice(PEKISTIRME)
    hal = _gecmis(sifat) if rng.random() < 0.6 else sifat
    return f"{konu} {pek + ' ' if pek else ''}{hal}", int(olumlu)


def yorum_uret(rng):
    r = rng.random()
    if r < 0.45:
        metin, duygu = _yargi(rng)
    elif r < 0.75:
        m1, d1 = _yargi(rng)
        m2, d2 = _yargi(rng)
        while d2 == d1:
            m2, d2 = _yargi(rng)
        metin, duygu = f"{m1} ama {m2}", d2
    else:
        m1, d1 = _yargi(rng)
        m2, d2 = _yargi(rng)
        while d2 != d1:
            m2, d2 = _yargi(rng)
        metin, duygu = f"{m1} ve {m2}", d1
    if rng.random() < 0.3:
        metin += rng.choice([" bir daha gelirim", " tavsiye ederim"] if duygu else [" bir daha gelmem", " tavsiye etmem"])
    return metin, duygu


def veri_seti(n, tohum=0):
    rng = np.random.default_rng(tohum)
    ciftler = [yorum_uret(rng) for _ in range(n)]
    return [m for m, _ in ciftler], [d for _, d in ciftler]


if __name__ == "__main__":
    for m, d in zip(*veri_seti(8, tohum=3)):
        print("😊" if d else "😠", m)
