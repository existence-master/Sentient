"""Spoken times become digits before a translation, and numbers that got lost are found (#187)."""

import pytest

from sentient.voice.numbers import missing, with_digits


@pytest.mark.parametrize(("code", "said", "written"), [
    ("en", "The train leaves at a quarter to nine, from platform four.", "The train leaves at 8:45, from platform four."),
    ("en", "Breakfast is from half past six to a quarter past ten.", "Breakfast is from 6:30 to 10:15."),
    ("en", "It closes at ten to six. It's twenty past eleven. Be there by five to three.",
     "It closes at 5:50. It's 11:20. Be there by 2:55."),
    ("en", "Quarter to one, and half past 12", "12:45, and 12:30"),
    ("en", "We are open from ten to six, for five to three people, and a quarter of nine is fine",
     "We are open from ten to six, for five to three people, and 8:45 is fine"),
    ("en", "He is half past caring. A quarter to go.", "He is half past caring. A quarter to go."),
    ("es", "Sale a las nueve menos cuarto y cierra a las seis menos diez.", "Sale a las 8:45 y cierra a las 5:50."),
    ("es", "A las siete y media, o a la una y veinte. Cuarto para las nueve.", "A las 7:30, o a la 1:20. 8:45."),
    ("es", "Quiero dos y media docena", "Quiero dos y media docena"),
    ("de", "Um halb acht, Viertel vor neun oder zehn vor sechs, fünf vor halb drei.", "Um 7:30, 8:45 oder 5:50, 2:25."),
    ("de", "Halb eins. Ein halb voller Bus.", "12:30. Ein halb voller Bus."),
    ("fr", "À neuf heures moins le quart, six heures moins dix, sept heures et demie ou 8h et quart.",
     "À 8:45, 5:50, 7:30 ou 8:15."),
    ("it", "Parte alle nove meno un quarto, chiude alle sette e mezza.", "Parte alle 8:45, chiude alle 7:30."),
    ("pt", "Sai às quinze para as nove e às sete e meia.", "Sai às 8:45 e às 7:30."),
    ("nl", "Om kwart voor negen, half acht of vijf voor half drie.", "Om 8:45, 7:30 of 2:25."),
    ("hi", "ट्रेन पौने नौ बजे, दुकान साढ़े सात बजे, सवा दस बजे, डेढ़ बजे", "ट्रेन 8:45 बजे, दुकान 7:30 बजे, 10:15 बजे, 1:30 बजे"),
    ("hi", "साढ़े सात सौ रुपये", "साढ़े सात सौ रुपये"),
    ("ru", "Поезд отходит без четверти девять, встретимся в половине восьмого.", "Поезд отходит 8:45, встретимся в 7:30."),
    ("ja", "電車は九時十五分前に出ます。七時半に会いましょう。", "電車は8:45に出ます。7:30に会いましょう。"),
    ("ja", "十九時半に会いましょう。二十三時十五分前、19時半", "十九時半に会いましょう。二十三時十五分前、19時半"),  # not cut apart
    ("ta", "எட்டு மணிக்கு", "எட்டு மணிக்கு"),
])
def test_times_in_words_become_digits(code, said, written):
    assert with_digits(said, code) == written


@pytest.mark.parametrize(("source", "translated", "lost"), [
    ("At 8:45.", "A las 8:45.", []),
    ("At 8:45.", "À 8 h 45", []),
    ("By 2:55.", "Bis 14:55.", []),
    ("At 7:30.", "Alle 7 e mezza.", []),
    ("At 8:45.", "A las nueve y cuarto.", ["8:45"]),
    ("At 8:45.", "A las 9:15.", ["8:45"]),
    ("19.90 euros, room 417", "19,90 Euro, Zimmer 417", []),
    ("1,500 people", "1.500 personas", []),
    ("Room 417 and 3 bags", "Habitación 471 y tres maletas", ["417"]),
    ("8:45", "८:४५ बजे", []),
    ("8:45", "8時45分", []),
    ("19.90 euros", "1990 euros", ["19.90"]),
    ("19.90 euros", "19 euros 90", []),
    ("1,500 people and 1,50,000 rupees", "1 500 personnes et 150000 roupies", []),
    ("1,500 people", "15 personnes", ["1,500"]),
    ("At 8:45.", "45 euros at 8.", ["8:45"]),
    ("At 8:45.", "A las 8 y 45.", []),
    ("At 7:30.", "A las 7:45.", ["7:30"]),
    ("At 7:00.", "A las 7:45.", ["7:00"]),
    ("At 7:00.", "A las 7.", []),
    ("At 7:30.", "A las 7.", ["7:30"]),
    ("At 7:30.", "Um halb 8.", []),
    ("At 12:30, on 12.05.2027", "00:30, le 12 mai 2027", []),
])
def test_numbers_that_got_lost(source, translated, lost):
    assert missing(source, translated) == lost
