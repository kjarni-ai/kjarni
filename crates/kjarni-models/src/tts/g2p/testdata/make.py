"""Writes what misaki, the G2P Kokoro ships with, makes of 230 English
sentences, of 60 more held out from tuning the rules, and of 60 with
heteronyms, in American and British English, for tests.rs.

    python make.py   # in this folder, with misaki[en] 0.9.4, spacy 3.8 and en_core_web_sm 3.8

misaki is run as Kokoro's pipeline runs it: spaCy's small English model for
part-of-speech tags, and espeak-ng for words its dictionaries lack. Each
sentence records the words that reached espeak-ng, where Kjarni asks
byt5-g2p instead.
"""
import json
from importlib.metadata import version

from misaki import en, espeak

SENTENCES = [
    # Plain prose
    "The quick brown fox jumps over the lazy dog.",
    "Hello world.",
    "She sells seashells by the seashore.",
    "It was the best of times, it was the worst of times.",
    "All happy families are alike; each unhappy family is unhappy in its own way.",
    "Call me Ishmael.",
    "The weather today is sunny with a light breeze from the west.",
    "Please close the door when you leave the room.",
    "We walked along the river until the sun went down.",
    "My grandmother keeps a garden full of roses and tomatoes.",
    "The library opens at nine and closes at five.",
    "Could you pass me the salt, please?",
    "Nobody knew where the old road used to go.",
    "The children laughed as the puppy chased its tail.",
    "A thousand stars filled the sky above the quiet village.",
    "He opened the letter slowly and began to read.",
    "The train was late again this morning.",
    "Our neighbours painted their fence a bright shade of blue.",
    "Learning a new language takes patience and practice.",
    "The museum has a famous collection of ancient coins.",
    "I think the meeting went well, don't you?",
    "Turn left at the bakery and walk two blocks north.",
    "The coffee smelled wonderful but tasted bitter.",
    "Every morning she runs three miles before breakfast.",
    "The storm knocked out the power across the whole town.",
    "He forgot his umbrella and got soaked on the way home.",
    "The teacher asked the students to write a short essay.",
    "Why do cats always land on their feet?",
    "The concert was cancelled because of the snow.",
    "Fresh bread is best eaten while it is still warm.",
    "The mountain path was steep, narrow and covered in ice.",
    "They whispered so the baby would not wake up.",
    "The kitchen clock stopped at a quarter past three.",
    "Somebody left a note on my desk this afternoon.",
    "The ship sailed into the harbour just before midnight.",
    "Reading in the dark is bad for your eyes, or so they say.",
    "The scientist carefully measured each sample twice.",
    "What a beautiful day for a picnic!",
    "The old man told stories about the war.",
    "Water boils at a lower temperature on a mountain.",
    # Numbers
    "There are 7 days in a week.",
    "The room holds 250 people.",
    "She was born in 1987.",
    "The year 2000 was a leap year.",
    "In 2008 the market crashed.",
    "The castle was built in 1066.",
    "We sold 1,234 tickets.",
    "The population is 8,400,000.",
    "It weighs 3.5 kilograms.",
    "Pi is roughly 3.14159.",
    "The temperature dropped to -5 degrees.",
    "Add 0.25 cups of sugar.",
    "He finished 1st and she finished 2nd.",
    "It is the 3rd time this week.",
    "Her 21st birthday is on the 22nd.",
    "The 100th visitor won a prize.",
    "Chapter 11 begins on page 305.",
    "Flight 714 leaves from gate 9.",
    "I counted 13 cats and 40 dogs.",
    "There were 1990s songs on the radio.",
    "Call 911 in an emergency.",
    "The score was 3 to 2.",
    "Room 101 is on the first floor.",
    "He ran 26.2 miles in 2015.",
    "The price rose by 12 percent.",
    "About 60% of people agreed.",
    "Only 0.5% of the samples failed.",
    "The 1800s saw rapid change.",
    "She scored 98 out of 100.",
    "The bridge is 1,280 metres long.",
    # Currency
    "The ticket costs $25.",
    "I paid $3.50 for coffee.",
    "It costs £10.",
    "The meal came to £7.99.",
    "Tickets are €40 each.",
    "He owes me $1,000.",
    "That will be $0.99, please.",
    "The house sold for $2,500,000.",
    "She found $1 on the street.",
    "The fine was €150.",
    # Times and dates
    "The meeting starts at 10:30.",
    "Wake me at 6:45 tomorrow.",
    "The shop closes at 5pm.",
    "Breakfast is served from 7am.",
    "The film begins at 8:00 p.m.",
    "Her birthday is on 4/7/1990.",
    "The deadline is 12/31/2025.",
    "We met on March 3rd, 2019.",
    "The war ended on 8 May 1945.",
    "The store opens on Monday, June 1st.",
    # Abbreviations and symbols
    "Mr. Smith met Mrs. Jones and Dr. Brown.",
    "St. Paul's Cathedral is in London.",
    "Bring snacks, drinks, etc. to the party.",
    "Use a pen, e.g. a black one.",
    "The answer, i.e. the right one, was simple.",
    "Prof. Lee teaches at the university.",
    "The U.S. and the U.K. signed the treaty.",
    "Salt & pepper are on the table.",
    "Email me @ home.",
    "Two + two is four.",
    "It is 50% off today.",
    "Rock & roll never dies.",
    "Jan. and Feb. are cold months.",
    "The co. was founded by Jr. members.",
    "Lt. Dan saluted Capt. Miller.",
    # Acronyms and capitals
    "NASA launched a new rocket.",
    "The FBI and the CIA work together.",
    "She works for the BBC.",
    "The USA has fifty states.",
    "I sent the PDF by email.",
    "The CEO spoke at the AI conference.",
    "UNESCO protects world heritage sites.",
    "The DNA test came back negative.",
    "He moved from NYC to LA.",
    "Turn on the TV, please.",
    "WHY ARE YOU SHOUTING?",
    "The URL was too long.",
    "Our GPU and CPU both overheated.",
    "The HTML page loaded slowly.",
    "She has a PhD in physics.",
    # Names and places
    "Shakespeare wrote Hamlet and Macbeth.",
    "Mozart was born in Salzburg.",
    "We flew from Chicago to Tokyo.",
    "Elizabeth and Margaret are sisters.",
    "The Amazon flows through Brazil.",
    "Einstein developed the theory of relativity.",
    "Beethoven composed nine symphonies.",
    "Napoleon was defeated at Waterloo.",
    "Leonardo painted the Mona Lisa.",
    "Cleopatra ruled Egypt.",
    "The Thames runs through London.",
    "Siobhan and Niamh visited Dublin.",
    "Reykjavík is the capital of Iceland.",
    "Nguyen moved to Saigon.",
    "Gandhi led India to independence.",
    "Tchaikovsky wrote The Nutcracker.",
    "Dostoevsky wrote Crime and Punishment.",
    "Xochitl lives in Oaxaca.",
    "The Rhine flows into the North Sea.",
    "Joaquin Phoenix starred in the film.",
    # Heteronyms
    "I read the newspaper every day.",
    "Yesterday I read a great book.",
    "Lead the way, I will follow.",
    "The pipe was made of lead.",
    "They live in a small house.",
    "We watched a live concert.",
    "The wind was strong today.",
    "Wind the clock before bed.",
    "Please record the meeting.",
    "She set a new world record.",
    "He will present the award.",
    "I bought her a present.",
    "Do not object to the plan.",
    "The object fell from the shelf.",
    "A tear rolled down her cheek.",
    "Do not tear the paper.",
    "Close the window, it is cold.",
    "The shop is close to the station.",
    "The soldier was wounded in battle.",
    "He wound the rope around the post.",
    "Wait a minute, please.",
    "The details were minute.",
    "The desert is hot and dry.",
    "Do not desert your friends.",
    "I used to live in Paris.",
    "We used the old map.",
    "Can you use this tool?",
    "There is no use crying.",
    "The bass guitar was loud.",
    "He caught a bass in the lake.",
    "They refuse to pay.",
    "Take out the refuse.",
    "Does the doe have fawns?",
    "The dove dove into the bushes.",
    "Please produce your ticket.",
    "We buy fresh produce at the market.",
    "Content is king.",
    "She was content with the result.",
    "Polish the Polish silver.",
    "The invalid had an invalid ticket.",
    # Contractions and possessives
    "I can't believe it's already Friday.",
    "We'll see what they've done.",
    "She's sure he'd agree.",
    "You're right, it isn't easy.",
    "They won't come and we shouldn't wait.",
    "Let's go to John's house.",
    "The dog's bone and the cats' toys are here.",
    "I'm tired but I'll keep going.",
    "Who's there? It's me.",
    "That's the children's playground.",
    # Hyphens, punctuation and quotes
    "It was a well-known fact.",
    "The state-of-the-art system failed.",
    "My mother-in-law is visiting.",
    "Wait... what did you say?",
    "He said, \"Come here!\"",
    "The plan (if it works) is brilliant.",
    "She paused — then smiled.",
    "Stop! Look! Listen!",
    "Is it true? Really?",
    "Twenty-one people came to the twenty-first party.",
    # Unknown and rare words
    "The flibbertigibbet chattered all day.",
    "Antidisestablishmentarianism is a long word.",
    "Kjarni runs transformer models locally.",
    "The zorblax glimmered in the dark.",
    "Supercalifragilisticexpialidocious!",
    "The quokka smiled at the camera.",
    "Defenestration is an unusual word.",
    "The chatbot hallucinated an answer.",
    "Grok the concept before you code it.",
    "The snollygoster lied again.",
    "We ate bibimbap and pho for dinner.",
    "The axolotl regenerated its limb.",
    "His sesquipedalian style annoyed readers.",
    "The petrichor after rain is lovely.",
    "She googled the word floccinaucinihilipilification.",
    # Mixed
    "On July 4th, 1776, 56 men signed the Declaration.",
    "The iPhone 15 costs about $799.",
    "Dr. Who travelled 900 years in the TARDIS.",
    "In 3 days, 2 hours and 15 minutes we leave.",
    "The 747 landed at 3:15 a.m. at JFK.",
    "Version 2.0 fixed 37 bugs.",
    "Mix 2 cups of flour with 1.5 cups of milk.",
    "The COVID-19 pandemic began in 2019.",
    "She earned €3,200 in March.",
    "World War II ended in 1945.",
    "King Henry VIII had six wives.",
    "Apollo 11 landed on the Moon in 1969.",
    "The A380 seats 525 passengers.",
    "My Wi-Fi password is long.",
    "The B-52 flew over the base.",
]

# Written after the rules were tuned on the sentences above, and not tuned
# on: how well the rules carry over.
HELD_OUT = [
    "The farmer will lead the cows to the barn.",
    "She read every letter twice before she answered.",
    "Please read the instructions carefully.",
    "The wind blew the leaves across the yard.",
    "We need to wind up this meeting soon.",
    "They live near the river and swim every summer.",
    "The band played live on the radio last night.",
    "He will record a new album next year.",
    "The record shows a steady rise in prices.",
    "I object to the way he spoke to her.",
    "Each object in the room had a label.",
    "The doctor tried to close the wound quickly.",
    "Keep your friends close and your enemies closer.",
    "The bow of the ship cut through the waves.",
    "She tied a red bow on the present.",
    "Take a bow after the performance.",
    "The sow and her piglets slept in the mud.",
    "Farmers sow their seeds in the spring.",
    "A row of houses stood along the street.",
    "They had a row about the money.",
    "The judge will sentence him on Friday.",
    "We have 15 minutes left.",
    "The recipe needs 2.5 cups of rice.",
    "Our team won 4 games in a row.",
    "He paid $45.50 for the jacket.",
    "The hotel charges £120 a night.",
    "The project took 18 months to finish.",
    "In 1492 Columbus sailed across the ocean.",
    "The 2nd floor has a great view.",
    "About 75% of the votes were counted.",
    "The concert hall seats 2,300 people.",
    "My phone battery is at 9 percent.",
    "The museum opened in 1903.",
    "She ran the race in 3.75 seconds less than last year.",
    "Room 205 is down the hall.",
    "Mrs. Patel teaches maths and science.",
    "Dr. Garcia will see you now.",
    "The UN held a summit in Geneva.",
    "I bought a new SSD for my laptop.",
    "The NHS employs over a million people.",
    "We drove from Boston to Philadelphia.",
    "The Sahara is the largest hot desert.",
    "Vienna is famous for its coffee houses.",
    "Mumbai is a busy city.",
    "The Pacific Ocean is very deep.",
    "Don't forget to lock the door.",
    "She'll be here in a minute.",
    "We've finished the first draft.",
    "It's been a long day.",
    "They'd rather stay at home.",
    "The old-fashioned clock ticked loudly.",
    "He's a self-taught musician.",
    "My brother-in-law lives in Texas.",
    "Wow! That was amazing.",
    "Are you coming with us?",
    "The answer is simple: work harder.",
    "She said, \"I will be there.\"",
    "The results (see below) were mixed.",
    "Rain, sleet and snow fell all day.",
    "Everyone loved the new playground.",
]


class Recording:
    """espeak-ng, recording what it was asked."""

    def __init__(self, british):
        self.inner = espeak.EspeakFallback(british=british)
        self.words = []

    def __call__(self, token):
        self.words.append(token.text)
        return self.inner(token)


# Heteronyms, each read by its part of speech, in both of their senses:
# how close the tagger brings the readings to misaki's.
HETERONYMS = [
    "I read the paper every morning.",
    "I read the paper yesterday.",
    "Please read the instructions.",
    "She will lead the team.",
    "The pipe was made of lead.",
    "They live in a small town.",
    "We watched the live broadcast.",
    "Please close the door.",
    "The station is close to the hotel.",
    "Keep your friends close.",
    "He plays bass in a band.",
    "They caught a bass in the lake.",
    "The bass line was too loud.",
    "She tied a bow in her hair.",
    "The actors bow at the end.",
    "Farmers sow the seeds in spring.",
    "The sow fed her piglets.",
    "A tear rolled down her cheek.",
    "Don't tear the page.",
    "The wind was cold.",
    "Wind the clock before bed.",
    "The wound healed slowly.",
    "She wound the rope around the post.",
    "I object to that remark.",
    "The object fell off the table.",
    "He gave her a present.",
    "They will present the results.",
    "She broke the world record.",
    "Please record the meeting.",
    "Fresh produce is sold here.",
    "The farms produce wheat.",
    "You need a permit to park here.",
    "They do not permit dogs inside.",
    "The desert is hot and dry.",
    "Soldiers who desert are punished.",
    "Wait a minute.",
    "The changes were minute.",
    "They sat in the front row.",
    "We row the boat across the lake.",
    "What is the use of it?",
    "We use this room for meetings.",
    "I used to live there.",
    "He used a hammer.",
    "Take the refuse to the bin.",
    "I refuse to go.",
    "She is content with her life.",
    "The content of the book is good.",
    "They signed the contract.",
    "Metal will contract in the cold.",
    "His conduct was poor.",
    "She will conduct the orchestra.",
    "The project starts in May.",
    "Project the image on the wall.",
    "Keep the colours separate.",
    "Separate the eggs.",
    "The estimate was too low.",
    "Estimate the cost first.",
    "Polish the silver spoons.",
    "He speaks Polish fluently.",
    "Does the shop open early?",
]


def main():
    assert len(SENTENCES) == len(set(SENTENCES)) >= 200, len(SENTENCES)
    assert not set(SENTENCES) & set(HELD_OUT)
    assert len(HETERONYMS) == len(set(HETERONYMS))
    g2ps = {}
    for dialect, british in (("us", False), ("gb", True)):
        fallback = Recording(british)
        g2ps[dialect] = (en.G2P(trf=False, british=british, fallback=fallback, unk=""), fallback)

    def run(texts):
        out = []
        for text in texts:
            case = {"text": text}
            for dialect, (g2p, fallback) in g2ps.items():
                fallback.words = []
                case[dialect] = g2p(text)[0]
                case[f"{dialect}_fallback"] = list(fallback.words)
            out.append(case)
        return out

    out = run(SENTENCES)
    doc = {
        "versions": {"misaki": version("misaki"), "spacy": version("spacy"),
                     "en_core_web_sm": version("en_core_web_sm")},
        "sentences": out,
        "held_out": run(HELD_OUT),
        "heteronyms": run(HETERONYMS),
    }
    with open("misaki.json", "w") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    for dialect in ("us", "gb"):
        n = sum(1 for c in out if c[f"{dialect}_fallback"])
        print(dialect, n, "sentences reach espeak-ng")


if __name__ == "__main__":
    main()
