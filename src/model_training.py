import os
import joblib
import xgboost as xgb
from src.logger import get_logger
from src.custom_exception import CustomException
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score

logger = get_logger(__name__)

class ModelTraining:
    def __init__(self,input_path,output_path):
        self.input_path = input_path
        self.output_path = output_path
        self.model = xgb.XGBClassifier()
        self.x_train = None
        self.x_test = None
        self.y_train = None
        self.y_test = None

        os.makedirs(self.output_path,exist_ok=True)

        logger.info("Model Training intialized..")
    
    def load_data(self):
        try:
            self.x_train = joblib.load(os.path.join(self.input_path,"x_train.pkl"))
            self.x_test = joblib.load(os.path.join(self.input_path,"x_test.pkl"))
            self.y_train = joblib.load(os.path.join(self.input_path,"y_train.pkl"))
            self.y_test = joblib.load(os.path.join(self.input_path,"y_test.pkl"))
            logger.info("Data loaded successfully.....")

        except Exception as e:
            logger.error(f"Error while loading data {e}")
            raise CustomException("Failed to load data",e)
        
    def train_model(self):
        try:
            self.model.fit(self.x_train,self.y_train)
            joblib.dump(self.model,os.path.join(self.output_path,"model.pkl"))
            logger.info("Training and saving of model done....")

        except Exception as e:
            logger.error(f"Error while training model {e}")
            raise CustomException("Failed to train model",e)
        
    
    def eval_model(self):
        try:
            training_score = self.model.score(self.x_train,self.y_train)
            logger.info(f"Training model score : {training_score}")

            y_pred = self.model.predict(self.x_test)

            accuracy = accuracy_score(self.y_test,y_pred)
            precision = precision_score(self.y_test,y_pred,average="weighted")
            recall = recall_score(self.y_test,y_pred,average="weighted")
            f1 = f1_score(self.y_test,y_pred,average="weighted")

            logger.info(f"Accuracy:{accuracy}; Precision:{precision}; Recall:{recall}; F1:{f1}")
            logger.info("Model evaluation done....")
        
        except Exception as e:
            logger.error(f"ERROR while evaluationg model {e}")
            raise CustomException("Failed to evaluatee model",e)

    def run(self):
        self.load_data()
        self.train_model()
        self.eval_model()  

        logger.info("Model training and evaluation Done....")


if __name__ == "__main__":
    trainer = ModelTraining("artifacts/processed","artifacts/models")
    trainer.run()