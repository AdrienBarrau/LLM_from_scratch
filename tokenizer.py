


class Tokenizer():
    def __init__(self,text):
        chars=set(text)     #removes the spares, keep only one representent per character
        self.char_to_int={char:i for i,char in enumerate (chars)}
        self.int_to_char={i:char for i,char in enumerate (chars)}
        self.vocab_size=len(chars)

    def encode(self,text):
        '''takes in str, return list of ints '''
        return [self.char_to_int[char] for char in text]

    def decode(self,ids):
        '''takes in list of ints, return str'''
        return ''.join([self.int_to_char[id] for id in ids]) 


# tests
text="Tel est pris qui croyait prendre. Bonjour madame la baronne,auriez vous du pa po pi po pu pu pa ainsi qu'une tarte à l'autoroute, saignante, merde"


tokenizer=Tokenizer(text)


print(tokenizer.decode(tokenizer.encode("Bonjour")))