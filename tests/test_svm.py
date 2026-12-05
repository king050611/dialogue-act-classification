from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from src.models.svm import SVMConfig, build_pipeline, load_model, predict, save_model


class SVMTests(unittest.TestCase):
    def setUp(self):
        self.texts=["news today .", "news report .", "why now ?", "what now ?", "please stop !", "please go !", "I promise .", "I agree ."]
        self.model=build_pipeline(SVMConfig(min_df=1))
        self.model.fit(self.texts,[0,0,1,1,2,2,3,3])

    def test_predict_and_unknown_words(self):
        prediction=predict(self.model,["what now ?","xyzunknown"])
        self.assertEqual(len(prediction),2)
        self.assertTrue(set(prediction)<=set(range(4)))

    def test_empty_inputs(self):
        for texts in ([],[""],["   "],[None]):
            with self.assertRaises(ValueError): predict(self.model,texts)

    def test_training_vocabulary_only(self):
        vectorizer=self.model.named_steps["tfidf"]
        before=dict(vectorizer.vocabulary_)
        idf=vectorizer.idf_.copy()
        predict(self.model,["validationonlyword ?", "testonlyword !"])
        self.assertNotIn("validationonlyword",vectorizer.vocabulary_)
        self.assertEqual(before,vectorizer.vocabulary_)
        np.testing.assert_array_equal(idf,vectorizer.idf_)

    def test_tokenization(self):
        tokens=self.model.named_steps["tfidf"].build_analyzer()("I don't ? a ! no")
        for token in ("i","don't","?","a","!","no"):
            self.assertIn(token,tokens)

    def test_persistence(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"model.joblib"
            save_model(path,self.model,SVMConfig(min_df=1),{"test":True})
            bundle=load_model(path)
            np.testing.assert_array_equal(predict(self.model,self.texts),predict(bundle["pipeline"],self.texts))
            self.assertEqual(bundle["metadata"],{"test":True})
