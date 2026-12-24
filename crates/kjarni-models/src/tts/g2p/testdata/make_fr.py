"""Writes what Kokoro's pipeline makes of French sentences, for french.rs's
tests: misaki's EspeakG2P("fr-fr"), which runs espeak-ng and maps its output
to Kokoro's symbols. Kjarni does not ship or call espeak-ng; its French rules
are its own, and these sentences check them.

    python make_fr.py   # in this folder, with misaki 0.9.4 and espeakng_loader 0.2.4

The held-out sentences were written before the rules and are only counted by
the tests, not shown, so they stay unseen by the rules. Numbers, dates, times,
money and abbreviations are kept for reference but not scored: Kjarni reads
them as French words its own way.
"""
import json
from importlib.metadata import version

from misaki.espeak import EspeakG2P

SENTENCES = [
    "Bonjour, comment allez-vous ?",
    "Je m'appelle Marie et j'habite à Paris.",
    "Le chat dort sur le canapé.",
    "Les enfants jouent dans le jardin.",
    "Il fait très beau aujourd'hui.",
    "Où est la gare, s'il vous plaît ?",
    "Je voudrais un café avec du lait.",
    "Nous allons à la plage demain.",
    "Le petit garçon mange une pomme rouge.",
    "Les livres sont sur la table.",
    "Elle chante très bien dans la chorale.",
    "Il faut acheter du pain, des œufs et du fromage.",
    "Quelle heure est-il ?",
    "Je ne comprends pas ce que tu dis.",
    "Mon frère travaille dans un hôpital.",
    "Le train part à huit heures du matin.",
    "Les fleurs du jardin sentent bon.",
    "Nous dînons dans un restaurant japonais.",
    "Quelle belle journée !",
    "Le chien court après la balle.",
    "Je dois étudier pour l'examen.",
    "Le film commence à neuf heures.",
    "Notre avion arrive à Lyon ce soir.",
    "Peux-tu m'aider avec cette boîte ?",
    "L'eau de la rivière est très froide.",
    "Je prends toujours un café avant le travail.",
    "Mes parents habitent près de la mer.",
    "Il fait froid, mets ton manteau.",
    "Le médecin m'a dit de me reposer.",
    "Les enfants jouent dehors jusqu'au soir.",
    "J'aime lire des romans policiers.",
    "La réunion était longue mais utile.",
    "Hier il a plu toute la nuit.",
    "Le bus est arrivé en retard.",
    "Combien coûte ce livre ?",
    "Je voudrais réserver une table pour deux personnes.",
    "Le musée ouvre à dix heures.",
    "Mon grand-père raconte des histoires de la guerre.",
    "Il y a beaucoup de monde sur la place.",
    "Les oiseaux chantent le matin.",
    # Sounds
    "Un bon vin blanc.",
    "Le roi et la reine sont au château.",
    "Ma fille a une feuille de papier.",
    "Le soleil brille sur la montagne.",
    "Les champs de blé sont jaunes.",
    "Ce garçon est gentil.",
    "Un oiseau chante sur la branche.",
    "Il est parti en voiture.",
    "Le professeur explique la leçon.",
    "La maison est grande et belle.",
    "Je suis heureux de vous voir.",
    "Ils ont acheté une nouvelle voiture.",
    "Elles sont allées au cinéma.",
    "Nous avons vu un grand arbre.",
    "Les hommes et les femmes travaillent ensemble.",
    "Il prend souvent le métro.",
    "Ils parlent rapidement.",
    "Le temps passe vite.",
    "C'est un ami de mon père.",
    "Ils étaient fatigués après le voyage.",
    # Function words and liaison
    "Les amis de Pierre sont ici.",
    "Mais je ne sais pas.",
    "On se voit après le cours.",
    "Je rentre chez moi parce que je suis fatigué.",
    "S'il pleut, nous restons à la maison.",
    "Dans un an, tout sera différent.",
    "Vous avez raison.",
    "Ils sont en vacances.",
    "C'est très important.",
    "Il n'y a plus de pain.",
    "Qu'est-ce que tu fais ce soir ?",
    "Elle a trois enfants.",
    "Ce sont mes amis.",
    "Nous en avons besoin.",
    "Tu es prêt ?",
]

NUMBERS = [
    "J'ai 25 ans.",
    "Nous avons acheté 3 kilos de pommes.",
    "La route fait 120 kilomètres.",
    "En 1985, ils se sont mariés.",
    "La ville compte 2500 habitants.",
    "Il y a 1000 personnes sur la place.",
    "Le train part à 7 heures.",
    "On se voit à 18h30.",
    "Le concert est le 24/12/2026.",
    "Ça coûte 15 euros.",
    "Le billet coûte 3,50 €.",
    "Le prix a augmenté de 20 %.",
    "M. Dupont est arrivé.",
    "Mme Martin est dans son bureau.",
    "Nous avons vu des chiens, des chats, etc.",
    "Je suis né le 3 mai 1990.",
    "Le 1er janvier est férié.",
    "Il a gagné 1 000 000 euros.",
    "La température est de 37,5 degrés.",
    "Le vol dure 2 heures et 45 minutes.",
    "Il a 71 ans et elle en a 80.",
    "Le score était de 97 à 91.",
]

HELD_OUT = [
    "Le gouvernement a approuvé la nouvelle loi.",
    "Nous avons trouvé un restaurant péruvien près du port.",
    "La petite fille a appris à faire du vélo toute seule.",
    "Les scientifiques étudient la fonte des glaciers.",
    "Cela fait deux semaines que je n'ai pas vu mon cousin.",
    "Le chanteur a annulé sa tournée pour des raisons de santé.",
    "Quand commencent les soldes d'hiver ?",
    "La pharmacie de garde est ouverte toute la nuit.",
    "Le ministre de la santé a présenté le nouveau plan.",
    "J'aimerais apprendre à cuisiner des plats traditionnels.",
    "Les supporters ont fêté la victoire dans les rues.",
    "La température est descendue à cinq degrés sous zéro.",
    "L'ordinateur s'est éteint pendant que j'écrivais le rapport.",
    "Je n'avais jamais vu un coucher de soleil aussi beau.",
    "Le prix de l'essence a encore augmenté cette semaine.",
    "Le tribunal a acquitté l'accusé faute de preuves.",
    "Nous habitons au troisième étage sans ascenseur.",
    "Le pianiste a répété pendant des heures avant le concert.",
    "Les baleines parcourent des milliers de kilomètres chaque année.",
    "Je veux changer de travail l'année prochaine.",
    "La police a arrêté deux suspects à Marseille.",
    "Ce pull en laine gratte beaucoup.",
    "Les retraités reçoivent leur pension au début du mois.",
    "Le volcan est entré en éruption la semaine dernière.",
    "Joyeux anniversaire, chère grand-mère !",
    "Ma fille étudie l'ingénierie à Toulouse.",
    "La glace du lac s'est brisée sous ses pieds.",
    "Nous attendons le bus depuis trois heures.",
    "Le film a gagné quatre prix au festival.",
    "Le potager donne des tomates, des poivrons et des courgettes.",
    "N'oublie pas d'éteindre la lumière en partant.",
    "Le plongeur a découvert l'épave d'un navire.",
    "Les exportations de blé ont augmenté de quinze pour cent.",
    "La finale se jouera au mois de mai.",
    "J'ai payé soixante euros pour le dîner.",
    "Le marathon fait quarante-deux kilomètres.",
    "La construction de la cathédrale a duré des siècles.",
    "Il est né dans un petit village de Bretagne.",
    "Le train à grande vitesse est très rapide.",
    "Nous avons voyagé en bateau de Nice à Bastia.",
    "Les jeunes utilisent beaucoup les réseaux sociaux.",
    "Il voulait gagner, mais elle était plus rapide.",
    "Les ingrédients sont la farine, le sucre, les œufs et le beurre.",
    "Le gardien a fermé la porte principale.",
    "La linguistique étudie le langage humain.",
    "Aide-moi à porter ces valises, s'il te plaît.",
    "Le tableau le plus célèbre du musée est de Monet.",
    "Aujourd'hui on paie presque tout avec le téléphone.",
    "Les fortes pluies ont provoqué des inondations.",
    "Les fresques de l'église ont été restaurées.",
    "J'espère que nous pourrons rester un peu plus longtemps.",
    "Ferme la fenêtre, il y a beaucoup de vent.",
    "Le professeur explique la leçon avec patience.",
    "J'ai oublié mon parapluie dans le bus.",
    "L'équipe a très bien joué hier soir.",
    "Nous avons mangé du poisson avec du riz.",
    "Le journal d'aujourd'hui parle des élections.",
    "Cet été nous partons à la montagne.",
    "Mon oncle cultive des vignes en Bourgogne.",
    "Faites fondre le beurre à feu doux.",
]


def main():
    g2p = EspeakG2P(language="fr-fr")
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
    with open("espeak_fr.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
