import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import os
from src.logger import get_logger
from src.custom_exception import CustomException

logger = get_logger(__name__)

class DataProcessing:
    def __init__(self,input_path,output_path):
        self.input_path = input_path
        self.output_path = output_path
        self.df = None

        os.makedirs(self.output_path,exist_ok=True)
        logger.info("Data Preprocessing initialized..")
    
    def load_data(self):
        try:
            self.df = pd.read_csv(self.input_path)
            logger.info("Data loaded Successfully..")
        except Exception as e:
            logger.error(f"Error while loading the data {e}")
            raise CustomException("Failed to load data",e)

    def preprocess(self):
        try:
            categorical = []
            numerical = []

            for col in self.df.columns:
                if self.df[col].dtype == 'object':
                    categorical.append(col)
                else:
                    numerical.append(col)

            self.df["Date"] = pd.to_datetime(self.df["Date"])
            self.df["Year"] = self.df["Date"].dt.year
            self.df["Month"] = self.df["Date"].dt.month
            self.df["Day"] = self.df["Date"].dt.day

            self.df.drop("Date",axis = 1,inplace=True) 

            for col in numerical:
                self.df[col].fillna(self.df[col].mean(), inplace=True)
            self.df.dropna(inplace=True)
            logger.info("Basic data Processing data {e}")
        
        except Exception as e:
            logger.error(f"Error while process data {e}")
            raise CustomException("Failed to preprocess data",{e})
    
    def label_encoder(self):
        try:
            categorical = [
                'Location',
                'WindGustDir',
                'WindDir9am',
                'WindDir3pm',
                'RainToday',
                'RainTomorrow'
            ]
            
            for col in categorical:
                label_encoder = LabelEncoder()
                self.df[col] = label_encoder.fit_transform(self.df[col])
                label_mappings = dict(zip(label_encoder.classes_,range(len(label_encoder.classes_))))
                logger.info(f"Label Mapping for {col}")
                logger.info(label_mappings)

            logger.info("Label Encoding Done....")

        except Exception as e:
            logger.info(f"Error While label encod data {e}")
            raise CustomException("Failed to label encode data.",e)
        
    
    def split_data(self):
        try:
            x = self.df.drop("RainTomorrow",axis=1)
            y = self.df["RainTomorrow"]

            logger.info(x.columns)

            x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

            joblib.dump(x_train,os.path.join(self.output_path,"x_train.pkl"))
            joblib.dump(x_test,os.path.join(self.output_path,"x_test.pkl"))
            joblib.dump(y_train,os.path.join(self.output_path,"y_train.pkl"))
            joblib.dump(y_test,os.path.join(self.output_path,"y_test.pkl"))

            logger.info("Splitted and saved successfully.")

        except Exception as e:
            logger.info(f"Error While splitting data {e}")
            raise CustomException("Failed to split data.",e)
        

    def run(self):
        self.load_data()
        self.preprocess()
        self.label_encoder()
        self.split_data()

        logger.info("Data Processing Completed.")
    
if __name__ == "__main__":
    processing = DataProcessing("artifacts/raw/data.csv","artifacts/processed")
    processing.run()
