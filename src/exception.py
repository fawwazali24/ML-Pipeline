import sys
from src.logger import logging

def error_message_detail(error, error_detail:sys):
    _,_,exc_tb = error_detail.exc_info() #everything regarding error stored in exc_tb, first 2 results not required for us
    file_name = exc_tb.tb_frame.f_code.co_filename
    error_message = f"Error occured in python script name[{file_name}] line number[{exc_tb.tb_lineno}] error message[{str(error)}]"

    return error_message
    

class CustomException(Exception):
    def __init__(self, error_message, error_detail:sys): #constructor for the class
        super().__init__(error_message) #calls the parent class constructor
        self.error_message=error_message_detail(error_message, error_detail=error_detail)

    def __str__(self):  #overwriting in the parent class for our custom exception so that the error message that we have passed gets printed in terminal
        return self.error_message
    

        
