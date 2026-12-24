"""Writes what Kokoro's pipeline makes of Brazilian Portuguese sentences, for
portuguese.rs's tests: misaki's EspeakG2P("pt-br"), which runs espeak-ng and
maps its output to Kokoro's symbols. Kjarni does not ship or call espeak-ng;
its Portuguese rules are its own, and these sentences check them.

    python make_pt.py   # in this folder, with misaki 0.9.4 and espeakng_loader 0.2.4

The held-out sentences were written before the rules and are only counted by
the tests, not shown, so they stay unseen by the rules. Numbers, dates, times,
money and abbreviations are kept for reference but not scored: Kjarni reads
them as Portuguese words its own way.
"""
import json
from importlib.metadata import version

from misaki.espeak import EspeakG2P

SENTENCES = [
    "Olá, tudo bem?",
    "Bom dia a todos.",
    "Meu nome é Ana e eu moro em São Paulo.",
    "O cachorro corre no parque.",
    "A casa da minha avó tem um jardim muito bonito.",
    "Hoje está muito quente na cidade.",
    "Onde fica a estação de trem?",
    "Eu queria um café com leite, por favor.",
    "Amanhã vamos à praia com os nossos amigos.",
    "O menino brinca com a bola vermelha.",
    "Os livros estão em cima da mesa.",
    "Ela canta muito bem no coral da igreja.",
    "Preciso comprar pão, ovos e queijo.",
    "Que horas são?",
    "Não entendo o que você diz.",
    "Meu irmão trabalha num hospital.",
    "O trem sai às oito da manhã.",
    "As flores do jardim cheiram muito bem.",
    "Vamos jantar num restaurante japonês.",
    "Que dia lindo!",
    "O gato dorme no sofá.",
    "Tenho que estudar para a prova.",
    "O filme começa às nove.",
    "Nosso voo chega ao Rio de Janeiro à tarde.",
    "Você pode me ajudar com esta caixa?",
    "A água do rio está muito fria.",
    "Sempre tomo café antes de ir ao trabalho.",
    "Meus pais moram perto do mar.",
    "Está frio, coloque o casaco.",
    "O médico me disse para descansar.",
    "As crianças brincam na rua até tarde.",
    "Eu gosto de ler romances policiais.",
    "A reunião foi longa mas útil.",
    "Ontem choveu a noite toda.",
    "O ônibus chegou atrasado.",
    "Quanto custa este livro?",
    "Gostaria de reservar uma mesa para duas pessoas.",
    "O museu abre às dez.",
    "Meu avô conta histórias da guerra.",
    "Tem muita gente na praça.",
    # Sounds: t and d before i, r and rr, s between vowels, x, ç, lh, nh, nasal vowels
    "A tia do Daniel tem dente de leite.",
    "O rato roeu a roupa do rei de Roma.",
    "O carro do Ricardo é caro.",
    "A casa da Rosa é azul.",
    "O peixe e a caixa estão no táxi.",
    "A criança come maçã e açúcar.",
    "O filho da mulher olha a palha.",
    "A senhora do banho tem um ninho.",
    "O pão, a mão e o cão.",
    "Eles põem os limões nos balões.",
    "O homem jovem tem fome.",
    "O sinal do Brasil é legal.",
    "O jogo do Jorge foi gigante.",
    "A guerra do Guilherme é longa.",
    "O quadro e o queijo estão aqui.",
    "Ele está com sede de água gelada.",
    "O hotel do Hugo é horrível.",
    "Ninguém viu o pinguim.",
    "O tempo está bom e o vento está forte.",
    "A porta da sala está aberta.",
    # Stress and accents
    "O café da cidade é famoso.",
    "Você já foi ao Pará?",
    "O telefone toca sempre de noite.",
    "A música clássica me acalma.",
    "O pássaro está na árvore.",
    "O ônibus para na avenida.",
    "Eles falam rápido e claramente.",
    "Os carros estacionados bloqueiam a rua.",
    "O lápis e o papel estão na mesa.",
    "A lâmpada da cozinha queimou.",
    # Function words
    "O livro do Marcos está na mesa da cozinha.",
    "Não sei, mas te digo amanhã.",
    "Nos vemos depois da aula.",
    "Vou para casa porque estou cansado.",
    "Se chover, ficamos em casa.",
]

NUMBERS = [
    "Tenho 25 anos.",
    "Compramos 3 quilos de maçã.",
    "A estrada tem 120 quilômetros.",
    "Em 1985 eles se casaram.",
    "A cidade tem 2500 habitantes.",
    "Tem 1000 pessoas na praça.",
    "O trem sai às 7.",
    "Nos vemos às 18:30.",
    "O show é no dia 24/12/2026.",
    "Custa 15 reais.",
    "O ingresso custa R$ 3,50.",
    "O preço subiu 20%.",
    "O Sr. Silva chegou.",
    "A Dra. Souza está no consultório.",
    "Vimos cães, gatos, etc.",
    "Nasci no dia 3 de maio de 1990.",
    "O dia 1º de janeiro é feriado.",
    "Ele ganhou R$ 1.000.000.",
    "A temperatura é de 37,5 graus.",
    "O voo dura 2 horas e 45 minutos.",
]

HELD_OUT = [
    "O governo aprovou a nova lei do trabalho.",
    "Encontramos um restaurante peruano perto do porto.",
    "A menina aprendeu a andar de bicicleta sozinha.",
    "Os cientistas estudam o derretimento das geleiras.",
    "Faz duas semanas que não vejo meu primo.",
    "O cantor cancelou a turnê por problemas de saúde.",
    "Quando começam as liquidações de janeiro?",
    "A farmácia de plantão fica aberta vinte e quatro horas.",
    "O ministro da saúde apresentou o novo plano.",
    "Eu gostaria de aprender a cozinhar pratos tradicionais.",
    "Os torcedores comemoraram a vitória nas ruas.",
    "A temperatura caiu para cinco graus abaixo de zero.",
    "O computador desligou enquanto eu escrevia o relatório.",
    "Nunca tinha visto um pôr do sol tão bonito.",
    "A gasolina subiu de novo esta semana.",
    "O tribunal absolveu o acusado por falta de provas.",
    "Moramos no terceiro andar sem elevador.",
    "O pianista ensaiou durante horas antes do concerto.",
    "As baleias migram milhares de quilômetros todo ano.",
    "Quero mudar de emprego no ano que vem.",
    "A polícia prendeu dois suspeitos em Salvador.",
    "Este casaco de lã pinica muito.",
    "Os aposentados recebem a pensão no começo do mês.",
    "O vulcão entrou em erupção na semana passada.",
    "Feliz aniversário, querida avó!",
    "Minha filha estuda engenharia em Curitiba.",
    "O gelo do lago quebrou sob os seus pés.",
    "Estamos esperando o ônibus há três horas.",
    "O filme ganhou quatro prêmios no festival.",
    "A horta dá tomates, pimentões e abobrinhas.",
    "Não esqueça de apagar a luz quando sair.",
    "O mergulhador descobriu os restos de um navio afundado.",
    "A exportação de soja cresceu quinze por cento.",
    "A final será disputada em maio.",
    "Paguei sessenta reais pelo jantar.",
    "A maratona tem quarenta e dois quilômetros.",
    "A catedral levou séculos para ser construída.",
    "Ele nasceu numa cidade pequena do Nordeste.",
    "O trem de alta velocidade é muito rápido.",
    "Viajamos de barco de Santos até Salvador.",
    "Os jovens de hoje usam muito as redes sociais.",
    "Ele queria ganhar, mas ela foi mais rápida.",
    "Os ingredientes são farinha, açúcar, ovos e manteiga.",
    "O segurança fechou a porta principal.",
    "A linguística estuda a linguagem humana.",
    "Me ajude a levar estas malas, por favor.",
    "O quadro mais famoso do museu é de Portinari.",
    "Hoje em dia quase tudo se paga pelo celular.",
    "As chuvas fortes provocaram enchentes.",
    "Os murais da igreja foram restaurados.",
    "Tomara que a gente possa ficar mais um pouco.",
    "Feche a janela, está ventando muito.",
    "O professor explica a lição com paciência.",
    "Esqueci o guarda-chuva no ônibus.",
    "O time jogou muito bem ontem à noite.",
    "Comemos peixe com arroz e feijão.",
    "O jornal de hoje fala das eleições.",
    "Neste verão vamos para a montanha.",
    "Meu tio planta café no interior.",
    "Derreta a manteiga em fogo baixo.",
]


def main():
    g2p = EspeakG2P(language="pt-br")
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
    with open("espeak_pt.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
