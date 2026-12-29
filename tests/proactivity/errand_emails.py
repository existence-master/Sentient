"""Made-up emails for the ready-made errands (#158): one or two per errand, and lookalikes that are none."""

from __future__ import annotations

from datetime import UTC, datetime

NOW = datetime(2027, 1, 4, 9, 0, tzinfo=UTC)  # a Monday


def mail(id_: str, sender: str, subject: str, body: str, *, labels: tuple[str, ...] = ("INBOX", "CATEGORY_UPDATES"), **extra) -> dict:
    address = sender.split("<")[1].rstrip(">")
    return {"id": id_, "thread_id": f"t-{id_}", "from": sender, "sender_email": address, "to": "maya@example.com",
            "subject": subject, "snippet": body[:120], "body": body, "date": "2027-01-04T08:00:00+00:00",
            "labels": list(labels), "url": f"https://mail.google.com/mail/u/0/#all/{id_}", **extra}


# (email, errand type, the day it should find)
ERRANDS = [
    (mail("checkin", "SkyJet <no-reply@skyjet.example>", "Online check-in is now open for your flight to Oslo",
          "Hi Maya,\nYour flight SJ 214 to Oslo leaves on Tuesday 5 January 2027 at 14:20. Check in now and pick your seat. "
          "Bags close 45 minutes before departure.\nManage preferences | Unsubscribe"), "flight_check_in", "2027-01-05"),
    (mail("renewal", "Pixelboard <billing@pixelboard.example>", "Your annual plan renews soon",
          "Hi Maya,\nYour Pixelboard Professional plan will automatically renew on January 11, 2027 for $144.00. No action is "
          "needed to keep your plan. You can change or cancel it in your account settings.\nUnsubscribe",
          headers={"list-unsubscribe": "<mailto:u@pixelboard.example>"}), "subscription_renewal", "2027-01-11"),
    (mail("trial", "Streamly <hello@streamly.example>", "Your free trial ends in 3 days",
          "Your Streamly Premium free trial ends on 7 January 2027. After that, your card will be charged 11.99 EUR a month "
          "unless you cancel before then."), "subscription_renewal", "2027-01-07"),
    (mail("hotel", "Staywell <noreply@staywell.example>", "Your booking at Hotel Lindgren is confirmed",
          "Booking number 4471920. Hotel Lindgren, Oslo. Check-in Friday 29 January 2027 from 15:00, check-out Sunday 31 "
          "January. Free cancellation until 22 January 2027 23:59. After that the first night is charged."),
     "reservation_to_cancel", "2027-01-22"),
    (mail("refund", "Lampery <support@lampery.example>", "Your refund has been processed",
          "Hi Maya,\nWe received your return of the blue desk lamp. Your refund of $42.50 has been initiated and will reach "
          "your card within 5-7 business days."), "refund_check", "2027-01-13"),
    (mail("price", "Pricewise <alerts@pricewise.example>", "Price alert: Aeron Lite chair is down 22%",
          "You are watching the Aeron Lite chair. The price dropped from $620 to $484 at OfficeBarn today. You asked us to "
          "tell you when it goes below $500."), "price_drop", None),
    (mail("form", "Priya Shah <priya@brightschool.example>", "Permission slip for the museum trip",
          "Hi Maya,\nI've attached the permission form for Arun's museum trip. Could you please fill it in, sign it and send it "
          "back by Friday 15 January?\nThanks, Priya", labels=("INBOX", "IMPORTANT")), "form_to_fill", "2027-01-15"),
    (mail("invoice", "Rohan Mehta <rohan@northwind.example>", "December design work",
          "Hi Maya,\nThe new landing page looks great, thank you! We haven't received your invoice for the December design work "
          "yet. Can you send it by 8 January so it makes this month's payments?\nRohan", labels=("INBOX", "IMPORTANT")),
     "invoice_to_send", "2027-01-08"),
]

# they never reach the model
PLAIN = [
    mail("news", "Travel Weekly <news@travelweekly.example>", "10 airlines we love",
         "Our favourite airlines this year, and where to fly next. Unsubscribe"),
    mail("sale", "ShoeBarn <deals@shoebarn.example>", "Price drop on your wishlist!", "Your wishlist price dropped. Sale ends "
         "tonight.", labels=("INBOX", "CATEGORY_PROMOTIONS")),
    mail("bill", "City Power <bills@citypower.example>", "Your invoice for December", "Your invoice of $81.20 is ready. It will "
         "be collected on 15 January."),
    mail("shipped", "Lampery <no-reply@lampery.example>", "Your order has shipped", "Your desk lamp is on its way. Returns are "
         "free for 30 days."),
    mail("scam", "Security Desk <billing@pc-guard.example>", "Your subscription will renew today for $499.99",
         "Your PC Guard plan will renew today for $499.99. If you did not authorize this charge, call +1 (800) 555-0199 now to "
         "cancel and get your refund."),
    mail("mine", "Maya Rao <maya@example.com>", "Invoice", "Could you please send me the invoice?", labels=("INBOX",)),
]

# qwen3:8b said yes to these, so code says no
NOT_THIS = [
    mail("to-pay", "Harbor Films <accounts@harborfilms.example>", "Invoice 2219", "Please find our invoice attached. Kindly pay the "
         "invoice within 30 days.", labels=("INBOX",)),
    mail("air-news", "AirNews <news@airnews.example>", "New: online check-in opens earlier", "From March, airlines on our site open "
         "online check-in 48 hours before every flight. Read the full story."),
]

# the words are there but the errand isn't: the model has to say no
LOOKALIKES = [
    mail("renewed", "Pixelboard <billing@pixelboard.example>", "Receipt: your plan was renewed", "Your Pixelboard plan was renewed "
         "today and $144.00 was charged. It renews again in a year. Thank you for staying with us."),
    mail("tips", "SaaS Notes <hello@saasnotes.example>", "Why auto-renewal is bad for customers", "This week's essay: a plan that "
         "auto-renews quietly is bad design. We compare how ten companies handle renewal reminders."),
    mail("received", "Rohan Mehta <rohan@northwind.example>", "Got it", "Hi Maya, thanks for the invoice, it arrived. When you "
         "send the next invoice, please use our new address. No rush, there is nothing open right now.", labels=("INBOX",)),
    mail("hotels-ad", "Staywell <offers@staywell.example>", "Winter in Lapland from 79 EUR", "Book your stay today. Your booking is "
         "safe with us: free cancellation until 2 days before on most hotels. See all offers."),
    mail("refunded", "Lampery <support@lampery.example>", "Refund complete", "Your refund was processed on 20 December and has "
         "already reached your card. Nothing else to do."),
    mail("form-done", "Priya Shah <priya@brightschool.example>", "Re: Permission slip", "Thank you Maya, the signed form you attached "
         "is complete, you don't need to fill in anything else.", labels=("INBOX",)),
]
