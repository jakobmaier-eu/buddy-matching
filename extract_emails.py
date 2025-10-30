import pandas as pd
import os

prefix = "prod"
newcomers_path= 'buddy_program_2022.csv'
volunteers_path = 'buddy_program_ip_paris_2022___budlunteer_registration.csv'

newcomers_data = pd.read_csv(os.path.join(prefix, newcomers_path), header=2)
volunteers_data = pd.read_csv(os.path.join(prefix, volunteers_path), header=2)

str_emails_newcomers = ""
count = 0
for email in newcomers_data['Email for contact']:
    str_emails_newcomers += email + ", "
    count += 1
print("Newcomer mails ("+str(count)+"): " + str_emails_newcomers)

str_emails_volunteers = ""
count = 0
for email in volunteers_data['Email for contact']:
    str_emails_volunteers += email + ", "
    count += 1
print("Volunteer mails ("+str(count)+"): " + str_emails_volunteers)

