"""Writes what Kokoro's pipeline makes of Italian sentences, for italian.rs's
tests: misaki's EspeakG2P("it"), which runs espeak-ng and maps its output to
Kokoro's symbols. Kjarni does not ship or call espeak-ng; its Italian rules
are its own, and these sentences check them.

    python make_it.py   # in this folder, with misaki 0.9.4 and espeakng_loader 0.2.4

The held-out sentences were written before the rules and were not used to
change them. espeak's open and closed e and o, and some of its r and z, come
from its own dictionary, which is GPL and not used here, so the tests score
words as well as whole sentences.
"""
import json
from importlib.metadata import version

from misaki.espeak import EspeakG2P

SENTENCES = [
    # Plain prose
    "Ciao, come stai?",
    "Buongiorno a tutti.",
    "Mi chiamo Giulia e abito a Roma.",
    "Il cane corre nel parco.",
    "La casa di mia nonna ha un giardino molto bello.",
    "Oggi fa molto caldo in città.",
    "Dov'è la stazione dei treni?",
    "Vorrei un caffè con il latte, per favore.",
    "Domani andiamo al mare con i nostri amici.",
    "Il bambino gioca con la sua palla rossa.",
    "I libri sono sopra il tavolo.",
    "Lei canta molto bene nel coro della chiesa.",
    "Devo comprare il pane, le uova e il formaggio.",
    "Che ore sono?",
    "Non capisco quello che dici.",
    "Mio fratello lavora in un ospedale.",
    "Il treno parte alle otto di mattina.",
    "I fiori del giardino profumano molto.",
    "Andiamo a cena in un ristorante giapponese.",
    "Che bella giornata!",
    "Il gatto dorme sul divano.",
    "Devo studiare per l'esame.",
    "Il film comincia alle nove.",
    "Il nostro volo arriva a Milano nel pomeriggio.",
    "Puoi aiutarmi con questa scatola?",
    "L'acqua del fiume è molto fredda.",
    "Faccio sempre colazione prima di andare al lavoro.",
    "I miei genitori vivono vicino al mare.",
    "Fa freddo, mettiti il cappotto.",
    "Il medico mi ha detto di riposare.",
    "I ragazzi giocano in strada fino a tardi.",
    "Mi piace leggere romanzi gialli.",
    "La riunione è stata lunga ma utile.",
    "Ieri ha piovuto tutta la notte.",
    "L'autobus è arrivato in ritardo.",
    "Quanto costa questo libro?",
    "Vorrei prenotare un tavolo per due persone.",
    "Il museo apre alle dieci.",
    "Mio nonno racconta storie della guerra.",
    "C'è molta gente in piazza.",
    # Sounds: c and g before e/i, ch and gh, gli, gn, sc, z, double consonants, s
    "Cento cinque ciliegie per Cecilia.",
    "Il gelato di Giorgio è già finito.",
    "Le chiavi della chiesa sono nel cassetto.",
    "I funghi crescono vicino ai laghi.",
    "La famiglia di mio figlio vive a Bologna.",
    "Il ragno sogna di bagnarsi nello stagno.",
    "Scendiamo dalla scala della scuola.",
    "Lo sciopero delle scienze è uno scherzo.",
    "La pizza e lo zucchero sono sul tavolo.",
    "La nonna mette la mozzarella nella pasta.",
    "Il tetto della torre è rotto.",
    "Sette fratelli abitano nella stessa casa.",
    "La rosa è sulla sedia del salotto.",
    "Lo sbaglio della sposa è stato sbadato.",
    "Guarda quel quadro antico.",
    "Il cuoco cuoce le uova in acqua.",
    "Gli zii di Luigi sono arrivati ieri.",
    "Questo è l'albero più alto del bosco.",
    "Hanno ragione, ho torto.",
    "Il re e la regina vivono in un castello.",
    # Stress and accents
    "La città è piena di turisti.",
    "Perché non vieni con noi?",
    "Lunedì andrò dal dentista.",
    "La università di Padova è antichissima.",
    "Il telefono suona sempre di notte.",
    "Prendiamo il tavolino vicino alla finestra.",
    "Gli uccelli cantano sugli alberi.",
    "Parlano velocemente e chiaramente.",
    "La musica classica mi rilassa.",
    "Le macchine parcheggiate bloccano la strada.",
    # Function words
    "Il libro di Marco è sul tavolo della cucina.",
    "Non lo so, ma te lo dirò domani.",
    "Ci vediamo dopo la lezione.",
    "Vado a casa perché sono stanco.",
    "Se piove, restiamo a casa.",
    # Numbers, dates, times, money and abbreviations follow in NUMBERS: espeak
    # reads some of them as Italian does not ("24/12" with "barra", a stop in
    # "1.000.000" as "zero"), so they are kept for reference but not scored.
]

NUMBERS = [
    "Ho 25 anni.",
    "Abbiamo comprato 3 chili di mele.",
    "La strada è lunga 120 chilometri.",
    "Nel 1985 si sono sposati.",
    "La città ha 2500 abitanti.",
    "Ci sono 1000 persone in piazza.",
    "Il treno parte alle 7.",
    "Ci vediamo alle 18:30.",
    "Il concerto è il 24/12/2026.",
    "Costa 15 euro.",
    "Il biglietto costa 3,50 €.",
    "Il prezzo è salito del 20%.",
    "Il Sig. Rossi è arrivato.",
    "La Dott.ssa Bianchi è in ufficio.",
    "Abbiamo visto cani, gatti, ecc.",
    "Sono nato il 3 maggio 1990.",
    "Il 1° gennaio è festa.",
    "Ha vinto 1.000.000 di euro.",
    "La temperatura è di 37,5 gradi.",
    "Il volo dura 2 ore e 45 minuti.",
]

HELD_OUT = [
    "Il governo ha approvato la nuova legge sul lavoro.",
    "Abbiamo trovato un ristorante peruviano vicino al porto.",
    "La bambina ha imparato ad andare in bicicletta da sola.",
    "Gli scienziati studiano lo scioglimento dei ghiacciai.",
    "Sono due settimane che non vedo mio cugino.",
    "Il cantante ha sospeso il tour per motivi di salute.",
    "Quando cominciano i saldi di gennaio?",
    "La farmacia di turno è aperta ventiquattro ore su ventiquattro.",
    "Il ministro della salute ha presentato il nuovo piano.",
    "Mi piacerebbe imparare a cucinare piatti tradizionali.",
    "I tifosi hanno festeggiato la vittoria per le strade.",
    "La temperatura è scesa a cinque gradi sotto zero.",
    "Il computer si è spento mentre scrivevo la relazione.",
    "Non avevo mai visto un tramonto così bello.",
    "La benzina è aumentata di nuovo questa settimana.",
    "Il tribunale ha assolto l'imputato per mancanza di prove.",
    "Viviamo al terzo piano senza ascensore.",
    "Il pianista si è esercitato per ore prima del concerto.",
    "Le balene migrano per migliaia di chilometri ogni anno.",
    "Voglio cambiare lavoro l'anno prossimo.",
    "La polizia ha arrestato due sospetti a Napoli.",
    "Questo maglione di lana punge molto.",
    "I pensionati ricevono la pensione all'inizio del mese.",
    "Il vulcano è entrato in eruzione la settimana scorsa.",
    "Buon compleanno, cara nonna!",
    "Mia figlia studia ingegneria a Torino.",
    "Il ghiaccio del lago si è rotto sotto i suoi piedi.",
    "Aspettiamo l'autobus da tre ore.",
    "Il film ha vinto quattro premi al festival.",
    "L'orto dà pomodori, peperoni e zucchine.",
    "Non dimenticare di spegnere la luce quando esci.",
    "Il sub ha scoperto i resti di una nave affondata.",
    "L'esportazione di olio è cresciuta del 15 per cento.",
    "La finale si giocherà il 28 maggio.",
    "Ho pagato 64 euro per la cena.",
    "La maratona è lunga 42 chilometri.",
    "La cattedrale è stata costruita in 600 anni.",
    "È nato nel 1977 in un paese della Sicilia.",
    "Il treno ad alta velocità raggiunge i 300 chilometri orari.",
    "Abbiamo viaggiato in nave da Genova a Palermo.",
    "I giovani di oggi usano molto i social.",
    "Lui voleva vincere, ma lei è stata più veloce.",
    "Gli ingredienti sono farina, zucchero, uova e burro.",
    "La guardia ha chiuso la porta principale.",
    "La linguistica studia il linguaggio umano.",
    "Aiutami a portare queste valigie, per favore.",
    "Il quadro più famoso del museo è di Caravaggio.",
    "Oggi quasi tutto si paga con il cellulare.",
    "Le piogge torrenziali hanno causato inondazioni.",
    "Gli affreschi della chiesa sono stati restaurati.",
    "Magari potessimo restare ancora un po'.",
    "Chiudi la finestra, c'è troppo vento.",
    "Il professore spiega la lezione con pazienza.",
    "Ho dimenticato l'ombrello sul treno.",
    "La squadra ha giocato benissimo ieri sera.",
    "Mangiamo gli spaghetti con le vongole.",
    "Il giornale di stamattina parla delle elezioni.",
    "Questa estate andremo in montagna.",
    "Mio zio coltiva l'uva in campagna.",
    "Sciogliete il burro a fuoco lento.",
]


def main():
    g2p = EspeakG2P(language="it")
    record = lambda s: {"text": s, "phonemes": g2p(s)[0]}
    out = {
        "versions": {
            "misaki": version("misaki"),
            "espeakng_loader": version("espeakng_loader"),
            "phonemizer": version("phonemizer-fork"),
        },
        "sentences": [record(s) for s in SENTENCES],
        "held_out": [record(s) for s in HELD_OUT],
        "numbers": [record(s) for s in NUMBERS],
    }
    with open("espeak_it.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
