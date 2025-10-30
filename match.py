import base64
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import List, Dict, Tuple, Union, Any

import pandas as pd
import numpy as np
import os
import pickle
from google_auth_oauthlib.flow import InstalledAppFlow
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
import math
from datetime import datetime

### CHANGE FOR P=production OR D=debug
os.environ["MODE"] = "P"

ALREADY_MATCHED_PENALTY = 6

SCOPES = ['https://www.googleapis.com/auth/gmail.send',
          'https://www.googleapis.com/auth/gmail.modify']

FILES = {"newcomers": "buddy_program_2022.csv",
         "students": "buddy_program_ip_paris_2022___budlunteer_registration.csv",
         "matchs": "matchs_2022.data",
         "log": "matching.log"
         }

NEWCOMERS = ["data_privacy", "name", "surname", "email", "year", "phdtrack", "studies", "gender",
             "gender_matching", "activities", "discover", "movie", "housing", "Jung"]

STUDENTS = ["data_privacy", "name", "surname", "email", "year", "phdtrack", "studies", "buddies", "gender",
            "gender_matching", "activities", "discover", "movie", "housing", "Jung"]

# https://www.researchgate.net/figure/MBTI-types-relations-matrix_tbl2_254457009
types = ["ESTJ", "ISTJ", "ESFJ", "ISFJ", "ESTP", "ISTP", "ESFP", "ISFP", "ENTJ", "INTJ",
         "ENTP", "INTP", "ENFJ", "INFJ", "ENFP", "INFP"]

diags = [[0.6, 0.35] * 8,
         [0.4, 0.6, 0.4, 0.35, 0.4, 0.6, 0.4, 0.55, 0.4, 0.15, 0.4, 0.35, 0.4, 0.15, 0.6],
         [0.8, 0.55, 0.55, 0.3, 0.8, 0.55, 0.75, 0.5, 0.35, 0.1, 0.55, 0.3, 0.35, 0.10],
         [0.6, 0.15, 0.35, 0.15, 0.6, 0.35, 0.55, 0.8, 0.15, 0.6, 0.35, 0.6, 0.15],
         [0.35, 0.10, 0.35, 0.10, 0.55, 0.3, 1, 0.75, 0.8, 0.55, 0.8, 0.55],
         [0.15, 0.35, 0.15, 0.8, 0.35, 0.6, 0.8, 0.35, 0.8, 0.35, 0.6],
         [0.55, 0.3, 1, 0.75, 0.8, 0.55, 0.55, 0.3, 0.55, 0.3],
         [0.35, 0.6, 0.8, 0.55, 0.6, 0.55, 0.35, 0.6, 0.35],
         [0.8, 0.55, 0.75, 0.5, 0.75, 0.5, 0.8, 0.55],
         [0.6, 0.35, 0.55, 0.6, 0.55, 0.8, 0.6],
         [0.55, 0.3, 0.8, 0.55, 1, 0.75],
         [0.35, 0.8, 0.6, 0.35, 0.8],
         [1, 0.75, 0.55, 0.3],
         [0.8, 0.55, 0.35],
         [0.75, 0.5],
         [0.55]]

matching_types = np.zeros((16, 16))

for i, diag in enumerate(diags):
    matching_types += np.diag(diag, k=i)

matching_types = np.tril(matching_types) + np.triu(matching_types.T, 1)


def isnan(a: Any):
    if isinstance(a, float):
        return math.isnan(a)
    return False


def log(*args):
    now = datetime.today().strftime("%d/%m/%y %H:%M:%S")
    with open(FILES["log"], "a") as log_file:
        for arg in args:
            log_file.write(f"[{now}] : {arg}\n")


def match(students: pd.DataFrame, newcomers: pd.DataFrame) -> Tuple[Dict[str, list], Dict[str, list]]:
    matching = {}
    treated = []
    if os.path.exists(FILES["matchs"]):
        with open(FILES["matchs"], "rb") as f:
            matching, treated = pickle.load(f)

    # First add all non existing keys:
    emails = students["email"].values
    max_assignations = students["buddies"].fillna(1).values
    for email in emails:
        if email not in matching.keys():
            matching[email] = []

    students["buddies"] = students["buddies"].fillna(2)

    # Generate possible assignations
    size_matchs = np.array([len(matchs) for matchs in matching.values()])

    # Shrink in function of already filled students
    students_free = students[size_matchs < max_assignations]
    size_matchs = size_matchs[size_matchs < max_assignations]
    max_assignations = students_free["buddies"].fillna(1).values

    non_matched_newcomers = newcomers[np.isin(newcomers["email"].values, treated, invert=True)]

    # Matching students with place left to newcomers that haven't been assigned
    matching_scores = np.zeros((students_free.shape[0], non_matched_newcomers.shape[0]))
    students_places = max_assignations - size_matchs

    log(f"There are {non_matched_newcomers.shape[0]} unmatched newcomers"
        f" and {np.sum(students_places)} places amongst the students")

    for i, (_, student) in enumerate(students_free.iterrows()):
        for j, (_, newcomer) in enumerate(non_matched_newcomers.iterrows()):
            matching_scores[i, j] = score(student, newcomer, matching)

    mails_to_send = {}

    treated_this_time = 0

    while students_free.shape[0] > 0 and non_matched_newcomers.shape[0] > 0:
        max_loc = np.unravel_index(matching_scores.argmax(), matching_scores.shape)
        # Once maximum is located remove the correct entries and update matching and treated
        email_newcomer = non_matched_newcomers["email"].values[max_loc[1]]
        email_student = students_free["email"].values[max_loc[0]]

        log(f"Matched {email_newcomer} with {email_student} with a score {matching_scores[max_loc]}")

        if email_student not in mails_to_send.keys():
            mails_to_send[email_student] = [email_newcomer]
        else:
            mails_to_send[email_student].append(email_newcomer)

        treated.append(email_newcomer)
        matching[email_student].append(email_newcomer)
        students_places[max_loc[0]] -= 1

        if students_places[max_loc[0]] == 0:
            students_places = np.delete(students_places, max_loc[0])
            students_free = students_free[students_free["email"] != email_student]
            matching_scores = np.delete(matching_scores, max_loc[0], axis=0)
        else:
            # Penalizing matched students to not overwhelm them
            matching_scores[max_loc[0]] = matching_scores[max_loc[0]] - ALREADY_MATCHED_PENALTY

        non_matched_newcomers = non_matched_newcomers[non_matched_newcomers["email"] != email_newcomer]
        matching_scores = np.delete(matching_scores, max_loc[1], axis=1)
        treated_this_time += 1

    log(f"{treated_this_time} newcomers have been treated, this means that there are still"
        f" {non_matched_newcomers.shape[0]} newcomers to treat.")

    with open(FILES["matchs"], 'wb+') as f:
        pickle.dump((matching, treated), f)

    return mails_to_send, matching


def score(student: pd.Series, newcomer: pd.Series, matchings: dict) -> float:
    weights = {
        "year": 6,
        "studies": 8,
        "gender_matching": 10,
        "phdtrack": 10,
        "activities": 4,
        "discover": 4,
        "movie": 3,
        "housing": 2,
        "Jung": 10
    }

    internal_score = 0

    def exact_scoring(name):
        return (newcomer.get(name, "") == student.get(name, "")) * weights[name]

    for filler in [newcomer, student]:
        filler["year"] = 0 if isnan(filler["year"]) else filler["year"]
        filler["studies"] = "" if isnan(filler["studies"]) else filler["studies"]
        filler["gender_matching"] = "N" if isnan(filler["gender_matching"]) else filler["gender_matching"]
        filler["phdtrack"] = "" if isnan(filler["phdtrack"]) else filler["phdtrack"]
        filler["activities"] = "" if isnan(filler["activities"]) else filler["activities"]
        filler["discover"] = "" if isnan(filler["discover"]) else filler["discover"]
        filler["housing"] = "" if isnan(filler["housing"]) else filler["housing"]
        filler["Jung"] = "" if isnan(filler["Jung"]) else filler["Jung"]

    internal_score += (newcomer.get("year", 0) <= student.get("year", 0)) * weights["year"]
    internal_score += np.sum(np.isin(student.get("studies", "").split(","), newcomer.get("studies", []).split(","))) * \
                      weights["studies"]
    internal_score += (student.get("gender_matching", "N") == "N" or student.get("gender_matching",
                                                                                 "N") == newcomer.get("gender", "N")) \
                      and (newcomer.get("gender_matching", "N") == "N" or newcomer.get("gender_matching",
                                                                                       "N") == student.get("gender",
                                                                                                           "N")) \
                      * weights["gender_matching"]
    internal_score += exact_scoring("phdtrack")
    internal_score += exact_scoring("activities")
    internal_score += (newcomer.get("discover", "") in student.get("discover", "")) * weights["discover"]
    internal_score += exact_scoring("housing")
    if student.get("Jung", "") in types and newcomer.get("Jung", "") in types:
        internal_score += matching_types[types.index(student["Jung"]), types.index(newcomer["Jung"])] * weights["Jung"]

    internal_score -= 6 * len(matchings.get(student.get("email"), []))

    return internal_score


def send_mails(mails, matchings):
    creds = None
    # The file token.json stores the user's access and refresh tokens, and is
    # created automatically when the authorization flow completes for the first
    # time.
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    # If there are no (valid) credentials available, let the user log in.
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                'credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        # Save the credentials for the next run
        with open('token.json', 'w') as token:
            token.write(creds.to_json())

    service = build('gmail', 'v1', credentials=creds)

    my_email = "buddyprogram.ipparis@gmail.com"

    for student_email, newcomers in mails.items():
        msg = MIMEMultipart('alternative')
        msg["Subject"] = "BUDDY PROGRAM: You have a new buddy."
        msg["From"] = my_email
        msg["To"] = student_email
        student = data_students[data_students["email"] == student_email].squeeze()

        message = f"""Dear {student.get("name")}, 

Thank you for participating in the IP Paris Buddy Program! We are glad to let you know that you have new buddies. With these buddies you will have {len(matchings[student_email])} buddies, congrats! We remind you that you may be assigned up to {student.get("buddies")} buddies for this year, as you stated in your registration, so keep an eye out for further e-mails like this one.

The contact details of your new buddies are:

"""

        for newcomer_email in newcomers:
            newcomer = data_newcomers[data_newcomers["email"] == newcomer_email].squeeze()
            message += f"""
------------------------------------------------
Name: {newcomer.get("name")} 
Family name: {newcomer.get("surname")}
E-mail address: {newcomer.get("email")}

And some information you may find useful:

Program: {newcomer.get("studies")}
Level: {["M1", "M2", "PhD"][int(newcomer.get("year")) - 1]}
------------------------------------------------
"""

        message += """
Please send them a warm e-mail to welcome them! A typical example is given below:

"Dear Buddy, 

Welcome to IP Paris! My name is Jane Doe and I will be your buddy. 

I'm in the M2 of the Computer Science and I'm here to help you find your way through the French academic system and IP Paris in particular. I can give you information about living in France, the IP Paris administration, public transport, housing, and a lot more. 

I would be happy to talk to you soon, even before your arrival on campus. If you wish, we could organise a call in the near future.

In the meantime, feel free to contact me with any questions. I'm always happy to help!

Best, 
Jane (She/Her)"

We hope you build a fruitful relationship with your buddy! Please do not hesitate to contact us if you feel overwhelmed and would not like more buddies to be assigned to you.

Sincerely,
The IP Paris Buddy Program team"""

        msg.attach(MIMEText(message, 'plain'))
        raw = base64.urlsafe_b64encode(msg.as_bytes())
        raw = raw.decode()
        body = {'raw': raw}

        if os.getenv("MODE") == "P":
            final_message = service.users().messages().send(userId="me", body=body).execute()
            log(f"Sent message with message Id : {final_message['id']}")
        elif os.getenv("MODE") == "D":
            log(f"Sent message to {student_email}", message)




if __name__ == "__main__":
    prefix = ""
    if os.getenv("MODE") == "D":
        prefix = "debug"
    elif os.getenv("MODE") == "P":
        prefix = "prod"
    else:
        raise OSError("MODE environement variable should be set to either D or P")

    for name, path in FILES.items():
        FILES[name] = os.path.join(prefix, path)

    data_newcomers = pd.read_csv(FILES["newcomers"], sep=",", skiprows=3, names=NEWCOMERS)
    data_students = pd.read_csv(FILES["students"], sep=",", skiprows=3, names=STUDENTS)

    mails_matched, matchings = match(data_students, data_newcomers)
    send_mails(mails_matched, matchings)
