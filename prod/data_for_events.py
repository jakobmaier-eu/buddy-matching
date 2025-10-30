import os
import pickle
import pandas as pd

# Small scraper that gets the data from the matching

FILES = {"newcomers": "buddy_program_2022.csv",
         "students": "buddy_program_ip_paris_2022___budlunteer_registration.csv",
         "matchs": "matchs_2022.data",
         "log": "matching.log"
         }

NEWCOMERS = ["data_privacy", "name", "surname", "email", "year", "phdtrack", "studies", "gender",
             "gender_matching", "activities", "discover", "movie", "housing", "Jung"]

STUDENTS = ["data_privacy", "name", "surname", "email", "year", "phdtrack", "studies", "buddies", "gender",
            "gender_matching", "activities", "discover", "movie", "housing", "Jung"]


def reshape_match_informations():
    if os.path.exists(FILES["matchs"]):
        with open(FILES["matchs"], "rb") as f:
            matching, treated = pickle.load(f)

    complete_matching = {}
    for student_mail, newcomer_mails in matching.items():
        student = data_students[data_students["email"] == student_mail].head(1)
        newcomers_datas = []
        for newcomer_mail in newcomer_mails:
            newcomer = data_newcomers[data_newcomers["email"] == newcomer_mail].head(1)
            newcomers_datas.append((newcomer["email"].values[0],
                                    newcomer["name"].values[0],
                                    newcomer["surname"].values[0]))

        complete_matching[(student["email"].values[0],
                           student["name"].values[0],
                           student["surname"].values[0])] = newcomers_datas

    return complete_matching


if __name__ == "__main__":
    data_newcomers = pd.read_csv(FILES["newcomers"], sep=",", skiprows=3, names=NEWCOMERS)
    data_students = pd.read_csv(FILES["students"], sep=",", skiprows=3, names=STUDENTS)

    data = reshape_match_informations()
    for student, newcomers in data.items():
        print(f"{student[1]} {student[2]} | {student[0]}:")
        for newcomer_mail, newcomer_name, newcomer_surname in newcomers:
            print(f"\t- {newcomer_name} {newcomer_surname} | {newcomer_mail}")
